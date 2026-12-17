// Standalone C++17 host helper to bootstrap Ascend HCOMM UBC_CTP (URMA) channels
// on top of an existing HCCL-registered symmetric workspace buffer.
// Zero PyTorch / pybind11 dependency: compiled once with plain `g++ -O2 -std=c++17 -shared -fPIC`
// against CANN's libascendcl, libhccl, and libhcomm, and loaded from Python via ctypes.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_channel.h>
#include <hcomm/hcomm_res.h>

namespace {

constexpr uint32_t kCombineNumLanes = 2;

inline uint32_t combine_num_lanes(uint32_t num_ranks) {
    return (num_ranks == 32u || num_ranks == 64u) ? kCombineNumLanes : 1u;
}

inline uint32_t combine_lane_table_offset(uint32_t lane, uint32_t num_owners, uint32_t num_ranks) {
    return lane * (num_owners + num_ranks);
}

#define TL_ACL_CHECK(cmd)                                                                        \
    do {                                                                                         \
        const auto _st = (cmd);                                                                  \
        if (_st != ACL_SUCCESS) {                                                                \
            throw std::runtime_error(std::string(#cmd) + " failed: " + std::to_string(_st));     \
        }                                                                                        \
    } while (0)

#define TL_HCOMM_CHECK(cmd)                                                                      \
    do {                                                                                         \
        const auto _st = static_cast<int>(cmd);                                                  \
        if (_st != 0) {                                                                          \
            throw std::runtime_error(std::string(#cmd) + " failed: " + std::to_string(_st));     \
        }                                                                                        \
    } while (0)

struct TlUrmaChannels {
    std::array<EndpointHandle, kCombineNumLanes> endpoints{};
    std::array<HcommMemHandle, kCombineNumLanes> memories{};
    std::vector<ChannelHandle> channels;
    std::vector<std::string> names;
    void* device_channels = nullptr;

    TlUrmaChannels(
        const char* hccl_group_name,
        void* buffer,
        uint64_t num_bytes,
        uint32_t rank_idx,
        uint32_t num_ranks,
        uint32_t num_jetties,
        const char* buffer_name_cstr,
        const std::vector<uint32_t>& rank_hosts,
        aclrtStream stream) {
        if (num_ranks <= 1u) {
            return;
        }
        const std::string buffer_name(buffer_name_cstr);

        HcclComm comm = nullptr;
        TL_HCOMM_CHECK(HcclCommGetHandleWithName(hccl_group_name, &comm));

        std::vector<uint32_t> rank_slots(num_ranks, 0u);
        uint32_t ranks_per_host = 0u;
        if (!rank_hosts.empty()) {
            if (rank_hosts.size() != num_ranks) {
                throw std::runtime_error("rank_hosts size mismatch");
            }
            std::map<uint32_t, std::vector<uint32_t>> hosts;
            for (uint32_t r = 0; r < num_ranks; ++r) {
                hosts[rank_hosts[r]].push_back(r);
            }
            if (hosts.size() <= 1u) {
                throw std::runtime_error("Combine URMA host IDs must span at least 2 hosts");
            }
            ranks_per_host = static_cast<uint32_t>(hosts.begin()->second.size());
            if ((ranks_per_host & (ranks_per_host - 1u)) != 0u) {
                throw std::runtime_error("ranks_per_host must be power of 2");
            }
            uint32_t slot = 0u;
            for (const auto& kv : hosts) {
                if (kv.second.size() != ranks_per_host) {
                    throw std::runtime_error("Uneven ranks per host");
                }
                for (uint32_t r : kv.second) {
                    rank_slots[r] = slot++;
                }
            }
        }

        uint32_t* layers = nullptr;
        uint32_t num_layers = 0u;
        TL_HCOMM_CHECK(HcclRankGraphGetLayers(comm, &layers, &num_layers));
        if (num_layers < 2u) {
            throw std::runtime_error("Expected >= 2 HCCL rank graph layers");
        }
        const uint32_t layer = layers[1];
        const uint32_t num_lanes = combine_num_lanes(num_ranks);

        std::array<std::vector<CommLink>, kCombineNumLanes> peers;
        std::vector<uint32_t> peer_ranks;
        for (uint32_t peer_idx = 0; peer_idx < num_ranks; ++peer_idx) {
            if (peer_idx == rank_idx ||
                (!rank_hosts.empty() && rank_hosts[peer_idx] == rank_hosts[rank_idx])) {
                continue;
            }
            CommLink* links = nullptr;
            uint32_t num_links = 0u;
            TL_HCOMM_CHECK(HcclRankGraphGetLinks(comm, layer, rank_idx, peer_idx, &links, &num_links));
            for (uint32_t lane = 0; lane < num_lanes; ++lane) {
                uint32_t link_idx = 0u;
                for (; link_idx < num_links; ++link_idx) {
                    if (links[link_idx].linkAttr.linkProtocol != COMM_PROTOCOL_UBC_CTP) {
                        continue;
                    }
                    if (num_lanes == 1u) {
                        break;
                    }
                    EndpointAttrBwCoeff width = 0;
                    TL_HCOMM_CHECK(HcclRankGraphGetEndpointInfo(
                        comm, rank_idx, &links[link_idx].srcEndpointDesc,
                        ENDPOINT_ATTR_BW_COEFF, sizeof(width), &width));
                    if (width == (lane == 0u ? 6 : 2)) {
                        break;
                    }
                }
                if (link_idx >= num_links) {
                    throw std::runtime_error("No UBC_CTP link to peer " + std::to_string(peer_idx) +
                                             " lane " + std::to_string(lane));
                }
                peers[lane].push_back(links[link_idx]);
            }
            peer_ranks.push_back(peer_idx);
        }
        if (peer_ranks.empty()) {
            throw std::runtime_error("No Combine URMA peers found");
        }

        struct Bootstrap {
            EndpointDesc descriptor{};
            uint32_t port = 0u;
        };
        std::vector<Bootstrap> local(num_lanes), remote;
        for (uint32_t lane = 0; lane < num_lanes; ++lane) {
            const auto& descriptor = peers[lane].front().srcEndpointDesc;
            local[lane].descriptor = descriptor;
            TL_HCOMM_CHECK(HcommEndpointCreate(&descriptor, &endpoints[lane]));
            CommMem region{};
            region.type = COMM_MEM_TYPE_DEVICE;
            region.addr = buffer;
            region.size = num_bytes;
            TL_HCOMM_CHECK(HcommMemReg(endpoints[lane], buffer_name.c_str(), &region, &memories[lane]));
            TL_HCOMM_CHECK(HcommEndpointGetListenPort(endpoints[lane], &local[lane].port));
            if (local[lane].port == 0u || local[lane].port > UINT16_MAX) {
                throw std::runtime_error("Invalid Hcomm listen port");
            }
        }

        std::vector<uint16_t> ports(num_ranks, 0u);
        if (num_lanes == 1u) {
            void* device_ports = nullptr;
            const size_t num_port_bytes = num_ranks * sizeof(uint16_t);
            TL_ACL_CHECK(aclrtMalloc(&device_ports, num_port_bytes + sizeof(uint16_t), ACL_MEM_MALLOC_NORMAL_ONLY));
            auto* local_port = static_cast<uint8_t*>(device_ports) + num_port_bytes;
            const auto port_value = static_cast<uint16_t>(local[0].port);
            TL_ACL_CHECK(aclrtMemcpy(local_port, sizeof(port_value), &port_value, sizeof(port_value), ACL_MEMCPY_HOST_TO_DEVICE));
            TL_HCOMM_CHECK(HcclAllGather(local_port, device_ports, 1, HCCL_DATA_TYPE_UINT16, comm, stream));
            TL_ACL_CHECK(aclrtSynchronizeStream(stream));
            TL_ACL_CHECK(aclrtMemcpy(ports.data(), num_port_bytes, device_ports, num_port_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
            TL_ACL_CHECK(aclrtFree(device_ports));
        } else {
            const size_t local_bytes = local.size() * sizeof(Bootstrap);
            const size_t remote_bytes = num_ranks * local_bytes;
            void* device_bootstrap = nullptr;
            TL_ACL_CHECK(aclrtMalloc(&device_bootstrap, remote_bytes + local_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
            auto* send_buf = static_cast<uint8_t*>(device_bootstrap) + remote_bytes;
            TL_ACL_CHECK(aclrtMemcpy(send_buf, local_bytes, local.data(), local_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
            TL_HCOMM_CHECK(HcclAllGather(send_buf, device_bootstrap, local_bytes, HCCL_DATA_TYPE_UINT8, comm, stream));
            TL_ACL_CHECK(aclrtSynchronizeStream(stream));
            remote.resize(num_ranks * num_lanes);
            TL_ACL_CHECK(aclrtMemcpy(remote.data(), remote_bytes, device_bootstrap, remote_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
            TL_ACL_CHECK(aclrtFree(device_bootstrap));
        }

        const uint32_t num_peers = static_cast<uint32_t>(peer_ranks.size());
        const uint32_t num_channels = std::max(num_jetties, num_peers);
        const uint32_t num_extra_channels = num_channels % num_peers;
        const uint32_t num_groups = (num_channels + num_peers - 1u) / num_peers;
        names.resize(num_lanes * num_channels);
        channels.resize(num_lanes * num_channels);

        for (uint32_t lane = 0; lane < num_lanes; ++lane) {
            std::vector<HcommChannelDesc> descs(num_channels);
            TL_HCOMM_CHECK(HcommChannelDescInit(descs.data(), num_channels));
            uint32_t channel_idx = 0u;
            for (uint32_t group_idx = 0; group_idx < num_groups; ++group_idx) {
                for (uint32_t peer_slot = 0; peer_slot < num_peers; ++peer_slot) {
                    const uint32_t peer_idx = peer_ranks[peer_slot];
                    if (group_idx + 1u == num_groups && num_extra_channels != 0u) {
                        if (rank_hosts.empty()) {
                            const uint32_t distance = (peer_idx + num_ranks - rank_idx) % num_ranks;
                            if (std::min(distance, num_ranks - distance) > num_extra_channels / 2u &&
                                !(num_extra_channels % 2u != 0u && distance == num_ranks / 2u)) {
                                continue;
                            }
                        } else {
                            const uint32_t peer_delta = rank_slots[rank_idx] ^ rank_slots[peer_idx];
                            if (peer_delta >= ranks_per_host + num_extra_channels) {
                                continue;
                            }
                        }
                    }
                    auto& name = names[lane * num_channels + channel_idx];
                    name = buffer_name + "/" + std::to_string(std::min(rank_idx, peer_idx)) + "-" +
                           std::to_string(std::max(rank_idx, peer_idx)) + "/" + std::to_string(group_idx);
                    if (num_lanes > 1u) {
                        name += "/lane" + std::to_string(lane);
                    }
                    auto& desc = descs[channel_idx];
                    desc.remoteEndpoint = (num_lanes == 1u)
                        ? peers[0][peer_slot].dstEndpointDesc
                        : remote[peer_idx * num_lanes + lane].descriptor;
                    desc.notifyNum = 3;
                    desc.memHandles = &memories[lane];
                    desc.memHandleNum = 1;
                    desc.role = (rank_idx < peer_idx) ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
                    desc.port = (num_lanes == 1u)
                        ? ports[std::min(rank_idx, peer_idx)]
                        : (rank_idx < peer_idx ? local[lane].port : remote[peer_idx * num_lanes + lane].port);
                    desc.channelName = name.c_str();
                    ++channel_idx;
                }
            }
            if (channel_idx != num_channels) {
                throw std::runtime_error("URMA channel count mismatch");
            }
            TL_HCOMM_CHECK(HcommChannelCreate(
                endpoints[lane], COMM_ENGINE_AIV, descs.data(), num_channels,
                channels.data() + lane * num_channels));
        }

        const uint32_t total_channels = num_lanes * num_channels;
        std::vector<int32_t> statuses(total_channels, 1);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
        while (true) {
            const auto result = HcommChannelGetStatus(channels.data(), total_channels, statuses.data());
            if (result != HCCL_E_AGAIN) {
                TL_HCOMM_CHECK(result);
            }
            if (result == 0) {
                bool ready = true;
                for (int32_t st : statuses) {
                    if (st != 0 && st != 1) {
                        throw std::runtime_error("Bad URMA channel status: " + std::to_string(st));
                    }
                    ready = ready && (st == 0);
                }
                if (ready) {
                    break;
                }
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("URMA channels did not connect before timeout");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        static_assert(sizeof(ChannelHandle) == sizeof(uint64_t));
        std::vector<ChannelHandle> table(num_lanes * (num_jetties + num_ranks), ChannelHandle{});
        for (uint32_t lane = 0; lane < num_lanes; ++lane) {
            const auto lane_channels = channels.begin() + lane * num_channels;
            const auto lane_table = table.begin() + combine_lane_table_offset(lane, num_jetties, num_ranks);
            std::copy_n(lane_channels, num_jetties, lane_table);
            std::set<ChannelHandle> owners(lane_table, lane_table + num_jetties);
            if (owners.size() != num_jetties || owners.count(ChannelHandle{}) != 0u) {
                throw std::runtime_error("Invalid or duplicate URMA owner SQ channels");
            }
            for (uint32_t peer_slot = 0; peer_slot < num_peers; ++peer_slot) {
                if (lane_channels[peer_slot] == ChannelHandle{}) {
                    throw std::runtime_error("Null URMA peer channel");
                }
                lane_table[num_jetties + peer_ranks[peer_slot]] = lane_channels[peer_slot];
            }
        }

        const size_t num_table_bytes = table.size() * sizeof(ChannelHandle);
        TL_ACL_CHECK(aclrtMalloc(&device_channels, num_table_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        TL_ACL_CHECK(aclrtMemcpy(device_channels, num_table_bytes, table.data(), num_table_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    ~TlUrmaChannels() {
        if (device_channels != nullptr) {
            aclrtFree(device_channels);
            device_channels = nullptr;
        }
        if (!channels.empty()) {
            HcommChannelDestroy(channels.data(), static_cast<uint32_t>(channels.size()));
            channels.clear();
        }
        for (uint32_t lane = 0; lane < kCombineNumLanes; ++lane) {
            if (memories[lane] != nullptr) {
                HcommMemUnreg(endpoints[lane], memories[lane]);
                memories[lane] = nullptr;
            }
            if (endpoints[lane] != nullptr) {
                HcommEndpointDestroy(endpoints[lane]);
                endpoints[lane] = nullptr;
            }
        }
    }
};

}  // namespace

extern "C" {

void* tl_urma_create(
    const char* hccl_group_name,
    uint64_t buffer_ptr,
    uint64_t num_bytes,
    uint32_t rank_idx,
    uint32_t num_ranks,
    uint32_t num_jetties,
    const char* buffer_name,
    const uint32_t* rank_hosts_ptr,
    uint32_t num_rank_hosts,
    uint64_t stream_ptr) {
    try {
        std::vector<uint32_t> rank_hosts;
        if (rank_hosts_ptr != nullptr && num_rank_hosts > 0u) {
            rank_hosts.assign(rank_hosts_ptr, rank_hosts_ptr + num_rank_hosts);
        }
        return new TlUrmaChannels(
            hccl_group_name,
            reinterpret_cast<void*>(static_cast<uintptr_t>(buffer_ptr)),
            num_bytes,
            rank_idx,
            num_ranks,
            num_jetties,
            buffer_name,
            rank_hosts,
            reinterpret_cast<aclrtStream>(static_cast<uintptr_t>(stream_ptr)));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tl_urma_create] rank=%u error: %s\n", rank_idx, e.what());
        return nullptr;
    }
}

uint64_t tl_urma_get_device_channels(void* handle) {
    if (handle == nullptr) {
        return 0ull;
    }
    return static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(static_cast<TlUrmaChannels*>(handle)->device_channels));
}

void tl_urma_destroy(void* handle) {
    delete static_cast<TlUrmaChannels*>(handle);
}

}  // extern "C"
