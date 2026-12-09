// Message rate against the number of sends in flight per rank (BriefKAsten's num_request_slots).
// Every rank sends M messages of K 16-byte records, each to a random peer, and keeps at most S MPI_Isends in flight.
// Receives mirror BriefKAsten: "persistent" keeps S MPI_ANY_SOURCE receives posted (Recv_init + Start, the default
// PersistentReceiver), "probe" uses Iprobe + Recv as peer-cache-bench did. A rank may send at most WINDOW messages
// ahead of what it has received, so nobody outruns the receivers without bound.
//
// Destinations: "all" = a random peer out of all p (flat), "grid" = a random peer in the own row or column of a
// rows x cols grid (~2 sqrt(p) peers). Every round is a bijection, so each rank receives exactly M messages.
//
// usage: slot-bench <M messages per rank> <K records> <all|grid> <S send slots> <persistent|probe> <WINDOW>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static inline std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    if (argc != 7) {
        if (rank == 0) std::fprintf(stderr, "usage: %s M K all|grid S persistent|probe WINDOW\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    long const M = std::atol(argv[1]);
    int const K = std::atoi(argv[2]);
    bool const grid = std::strcmp(argv[3], "grid") == 0;
    int const S = std::atoi(argv[4]);
    bool const persistent = std::strcmp(argv[5], "persistent") == 0;
    long const WINDOW = std::atol(argv[6]);
    int const TAG = 7;

    int rows = static_cast<int>(std::sqrt(static_cast<double>(p)));
    while (p % rows != 0) --rows;
    int const cols = p / rows;
    int const my_row = rank / cols, my_col = rank % cols;

    // round r: the same shift on every rank, so destinations form a permutation
    auto dest = [&](long r) {
        std::uint64_t h = mix(static_cast<std::uint64_t>(r) * 0x9e3779b97f4a7c15ULL + 1);
        if (!grid) return static_cast<int>((rank + 1 + h % (p - 1)) % p);
        if (rows == 1 || (h & 1)) return my_row * cols + static_cast<int>((my_col + 1 + (h >> 1) % (cols - 1)) % cols);
        return static_cast<int>((my_row + 1 + (h >> 1) % (rows - 1)) % rows) * cols + my_col;
    };

    std::size_t const msg_bytes = 16 * static_cast<std::size_t>(K);
    std::vector<std::vector<char>> send_buf(S, std::vector<char>(msg_bytes, 1));
    std::vector<MPI_Request> send_req(S, MPI_REQUEST_NULL);
    std::vector<int> free_slots;
    std::vector<std::vector<char>> recv_buf(persistent ? S : 1, std::vector<char>(msg_bytes));
    std::vector<MPI_Request> recv_req(persistent ? S : 0, MPI_REQUEST_NULL);
    std::vector<int> idx(S);

    auto run = [&](long msgs, bool measure) {
        long sent = 0, received = 0, polls = 0, full_slot_waits = 0;
        double poll_time = 0;
        free_slots.clear();
        for (int s = S - 1; s >= 0; --s) free_slots.push_back(s);
        if (persistent) {
            for (int s = 0; s < S; ++s) {
                MPI_Recv_init(recv_buf[s].data(), static_cast<int>(msg_bytes), MPI_BYTE, MPI_ANY_SOURCE, TAG,
                              MPI_COMM_WORLD, &recv_req[s]);
            }
            MPI_Startall(S, recv_req.data());
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double const t0 = MPI_Wtime();
        while (received < msgs || sent < msgs) {
            double const tp = MPI_Wtime();
            // one poll: reclaim finished sends, then receive what has arrived
            int n_done = 0;
            MPI_Testsome(S, send_req.data(), &n_done, idx.data(), MPI_STATUSES_IGNORE);
            if (n_done != MPI_UNDEFINED) {
                for (int i = 0; i < n_done; ++i) free_slots.push_back(idx[i]);
            }
            if (persistent) {
                MPI_Testsome(S, recv_req.data(), &n_done, idx.data(), MPI_STATUSES_IGNORE);
                if (n_done != MPI_UNDEFINED) {
                    for (int i = 0; i < n_done; ++i) {
                        ++received;
                        MPI_Start(&recv_req[idx[i]]);
                    }
                }
            } else {
                int flag = 0;
                MPI_Status st;
                MPI_Iprobe(MPI_ANY_SOURCE, TAG, MPI_COMM_WORLD, &flag, &st);
                if (flag) {
                    MPI_Recv(recv_buf[0].data(), static_cast<int>(msg_bytes), MPI_BYTE, st.MPI_SOURCE, TAG,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    ++received;
                }
            }
            poll_time += MPI_Wtime() - tp;
            ++polls;
            // send while a slot is free and the window allows
            while (sent < msgs && sent < received + WINDOW) {
                if (free_slots.empty()) {
                    ++full_slot_waits;
                    break;
                }
                int const s = free_slots.back();
                free_slots.pop_back();
                MPI_Isend(send_buf[s].data(), static_cast<int>(msg_bytes), MPI_BYTE, dest(sent), TAG, MPI_COMM_WORLD,
                          &send_req[s]);
                ++sent;
            }
        }
        double const local = MPI_Wtime() - t0;
        MPI_Waitall(S, send_req.data(), MPI_STATUSES_IGNORE);
        if (persistent) {
            // every rank received exactly msgs, so all posted receives are still pending
            for (auto& r : recv_req) MPI_Cancel(&r);
            MPI_Waitall(S, recv_req.data(), MPI_STATUSES_IGNORE);
            for (auto& r : recv_req) {
                if (r != MPI_REQUEST_NULL) MPI_Request_free(&r);
            }
        }
        double tmax, poll_us = polls > 0 ? poll_time * 1e6 / static_cast<double>(polls) : 0, poll_us_max;
        double waits = static_cast<double>(full_slot_waits), waits_avg;
        MPI_Reduce(&local, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&poll_us, &poll_us_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&waits, &waits_avg, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (measure && rank == 0) {
            std::printf(
                "RESULT p=%d peers=%s K=%d bytes=%zu S=%d recv=%s window=%ld M=%ld time_s=%.3f us_per_msg=%.2f "
                "kmsg_per_s=%.1f poll_us_max=%.3f full_slot_waits_avg=%.0f\n",
                p, grid ? "grid" : "all", K, msg_bytes, S, persistent ? "persistent" : "probe", WINDOW, msgs, tmax,
                tmax * 1e6 / static_cast<double>(msgs), static_cast<double>(msgs) / tmax / 1e3, poll_us_max,
                waits_avg / p);
            std::fflush(stdout);
        }
    };
    run(std::max(1L, M / 10), false);  // warm-up: connections, page faults
    run(M, true);
    MPI_Finalize();
}
