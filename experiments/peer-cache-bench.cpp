// Per-message cost of small point-to-point messages to many peers, with and without cache pressure.
// Models flat async ruler chasing: every received message carries K records, each record touches one random
// 32-byte entry of a local array (the list data), and every received message lets one new message go out.
//
// Destinations: "all" = a random peer out of all p (flat), "grid" = a random peer in the own row or column
// of a rows x cols grid (~2 sqrt(p) peers, like grid indirection), with the same message size.
// Every round is a bijection, so each rank receives exactly M messages.
//
// usage: peer-cache-bench <M messages per rank> <log2 array entries per rank, -1 = none> <K records> <all|grid>
#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct Entry {
    std::uint64_t a, b, c, d;
};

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
    if (argc != 5) {
        if (rank == 0) std::fprintf(stderr, "usage: %s M log2N K all|grid\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    long const M = std::atol(argv[1]);
    int const log2n = std::atoi(argv[2]);
    int const K = std::atoi(argv[3]);
    bool const grid = std::strcmp(argv[4], "grid") == 0;
    constexpr int SLOTS = 8;      // BriefKAsten DEFAULT_NUM_REQUEST_SLOTS
    constexpr long WINDOW = 64;   // messages a rank may send ahead of what it received (active rulers)
    int const TAG = 7;

    std::size_t const n = log2n < 0 ? 0 : (std::size_t{1} << log2n);
    std::vector<Entry> data(n);
    for (std::size_t i = 0; i < n; ++i) data[i] = {i, i, i, i};
    std::uint64_t sink = 0;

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
    std::vector<std::vector<char>> send_buf(SLOTS, std::vector<char>(msg_bytes, 1));
    std::vector<MPI_Request> req(SLOTS, MPI_REQUEST_NULL);
    std::vector<char> recv_buf(msg_bytes);
    std::mt19937_64 rng(rank * 7919 + 1);

    double touch_time = 0;
    auto run = [&](long msgs, bool measure) {
        long sent = 0, received = 0;
        touch_time = 0;
        MPI_Barrier(MPI_COMM_WORLD);
        double const t0 = MPI_Wtime();
        while (received < msgs || sent < msgs) {
            // send while a slot is free and the window allows
            while (sent < msgs && sent < received + WINDOW) {
                int idx = -1;
                for (int s = 0; s < SLOTS; ++s) {
                    if (req[s] == MPI_REQUEST_NULL) { idx = s; break; }
                    int done = 0;
                    MPI_Test(&req[s], &done, MPI_STATUS_IGNORE);
                    if (done) { idx = s; break; }
                }
                if (idx < 0) break;
                MPI_Isend(send_buf[idx].data(), static_cast<int>(msg_bytes), MPI_BYTE, dest(sent), TAG,
                          MPI_COMM_WORLD, &req[idx]);
                ++sent;
            }
            int flag = 0;
            MPI_Status st;
            MPI_Iprobe(MPI_ANY_SOURCE, TAG, MPI_COMM_WORLD, &flag, &st);
            if (flag) {
                MPI_Recv(recv_buf.data(), static_cast<int>(msg_bytes), MPI_BYTE, st.MPI_SOURCE, TAG, MPI_COMM_WORLD,
                         MPI_STATUS_IGNORE);
                ++received;
                if (n > 0) {
                    auto const ts = std::chrono::steady_clock::now();
                    for (int k = 0; k < K; ++k) {
                        Entry& e = data[rng() & (n - 1)];
                        e.b += e.a;
                        sink += e.c;
                    }
                    touch_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
                }
            }
        }
        MPI_Waitall(SLOTS, req.data(), MPI_STATUSES_IGNORE);
        double const local = MPI_Wtime() - t0;
        double tmax, touch_max;
        MPI_Reduce(&local, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&touch_time, &touch_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (measure && rank == 0) {
            std::printf("RESULT p=%d peers=%s log2n=%d K=%d M=%ld time_s=%.3f us_per_msg=%.2f touch_us_per_msg=%.2f\n",
                        p, grid ? "grid" : "all", log2n, K, msgs, tmax, tmax * 1e6 / msgs, touch_max * 1e6 / msgs);
            std::fflush(stdout);
        }
    };
    run(std::max(1L, M / 10), false);  // warm-up: connections, page faults
    run(M, true);
    if (sink == 42) std::printf("%llu\n", static_cast<unsigned long long>(sink));
    MPI_Finalize();
}
