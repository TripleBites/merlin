// merlin.cpp - Merlin core
//
// A ternary {-1, 0, +1} network whose weights keep learning after deployment.
// Every weight is one byte:   [ 6-bit counter | 2-bit trit ]
//
// C++ only runs the hot loops. Python does everything else (ES loop, fitness,
// data, schedules, experiments). The whole interface is three calls:
//
//   forward(x)            outputs of the clean model
//   evaluate(x, seeds)    outputs of a +/- low-rank perturbation per seed
//   apply(seeds, votes)   turn each pair's vote into weight changes,
//                         through the selected plasticity rule
//
// Sections:  1 Trit   2 TWeight   3 Plasticity rules   4 Noise
//            5 Dense  6 Model     7 Python bindings

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace merlin
{

    using Act = int8_t;  // activations
    using Acc = int32_t; // accumulators

    // ================================================================ 1. Trit
    // The values are the 2-bit storage codes: bit 0 = nonzero, bit 1 = sign.
    enum class Trit : uint8_t
    {
        Zero = 0b00,
        Positive = 0b01,
        Negative = 0b11
    };

    constexpr int to_int(Trit t)
    { // branchless: 00->0, 01->+1, 11->-1
        const int nz = uint8_t(t) & 1;
        return nz - 2 * (nz & (uint8_t(t) >> 1));
    }

    template <class T>
    constexpr Trit to_trit(T v) { return v > 0 ? Trit::Positive : v < 0 ? Trit::Negative
                                                                        : Trit::Zero; }

    static_assert(to_int(Trit::Negative) == -1 && to_int(Trit::Positive) == 1 && to_int(Trit::Zero) == 0);

    // ================================================================ 2. TWeight
    // bits [7..2] signed counter (-32..31), bits [1..0] Trit
    class TWeight
    {
    public:
        static constexpr int kMin = -32, kMax = 31;

        constexpr Trit ternary() const { return Trit(raw_ & 0b11); }
        constexpr int value() const { return to_int(ternary()); }
        constexpr int counter() const { return int(int8_t(raw_)) >> 2; }

        constexpr void set_ternary(Trit t) { raw_ = uint8_t((raw_ & 0b1111'1100) | uint8_t(t)); }
        constexpr void set_counter(int c)
        {
            c = std::clamp(c, kMin, kMax);
            raw_ = uint8_t((uint8_t(c) << 2) | (raw_ & 0b11));
        }

        uint8_t raw_ = 0;
    };
    static_assert(sizeof(TWeight) == 1);

    // ================================================================ 3. Plasticity rules
    // A rule decides how one weight responds to one vote. Add new rules here.
    enum class Rule : uint8_t
    {
        Counter, // baseline: every vote moves the counter by one
        Meta,    // metaplastic: votes that pull a confident weight back toward 0
                 // only get through with probability 1 - tanh^2(meta * |counter| / 31)
    };

    struct Plasticity
    {
        Rule rule = Rule::Counter;
        int flip_at = 16;  // |counter| >= flip_at  -> trit becomes +/-1
        int zero_at = 4;   // |counter| <  zero_at  -> trit becomes 0
        int min_vote = -1; // |vote total| needed to act (-1 = auto, ~1 noise std)
        float meta = 0.5f; // Meta rule strength (0 behaves like Counter)
    };

    // `coin` is uniform in [0,1), fixed per weight per step. Returns true if the trit changed.
    inline bool plastic_update(TWeight &w, Trit vote, const Plasticity &p, float coin)
    {
        const int v = to_int(vote), c = w.counter();
        if (v == 0)
            return false;

        if (p.rule == Rule::Meta && v * c < 0)
        { // vote pulls toward forgetting
            const float t = std::tanh(p.meta * float(std::abs(c)) / float(TWeight::kMax));
            if (coin >= 1.0f - t * t)
                return false;
        }

        const Trit before = w.ternary();
        const int n = std::clamp(c + v, TWeight::kMin, TWeight::kMax);
        w.set_counter(n);
        if (n >= p.flip_at)
            w.set_ternary(Trit::Positive);
        else if (n <= -p.flip_at)
            w.set_ternary(Trit::Negative);
        else if (n > -p.zero_at && n < p.zero_at)
            w.set_ternary(Trit::Zero);
        return w.ternary() != before; // in between: hysteresis, keep
    }

    // ================================================================ 4. Noise
    inline constexpr int kMaxRank = 8;

    constexpr uint64_t splitmix64(uint64_t x)
    {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    // Same (seed, layer, matrix, index) -> same trit on every device. Never stored.
    inline int8_t noise(uint64_t seed, uint32_t layer, uint32_t matrix, uint64_t i)
    {
        const uint64_t x = splitmix64(seed ^ (uint64_t(layer) << 48) ^ (uint64_t(matrix) << 44) ^ i);
        return int8_t((x & 3) == 0 ? 1 : (x & 3) == 1 ? -1
                                                      : 0);
    }

    // One member's low-rank perturbation of one layer: E = A B^T
    struct LowRank
    {
        std::vector<int8_t> A, B; // A: rows x R, B: cols x R
    };

    // ================================================================ 5. Dense
    struct Dense
    {
        int in, out, out_shift;
        uint32_t id;
        std::vector<TWeight> w; // row-major: row r feeds output neuron r

        Dense(int in_, int out_, uint32_t id_)
            : in(in_), out(out_), out_shift(1), id(id_), w(size_t(in_) * size_t(out_))
        {
            while ((1 << (2 * out_shift)) <= in)
                ++out_shift; // ~log2(sqrt(in)) + 1
        }

        LowRank noise_for(uint64_t seed, int R) const
        {
            LowRank n{std::vector<int8_t>(size_t(out) * R), std::vector<int8_t>(size_t(in) * R)};
            for (size_t i = 0; i < n.A.size(); ++i)
                n.A[i] = noise(seed, id, 0, i);
            for (size_t i = 0; i < n.B.size(); ++i)
                n.B[i] = noise(seed, id, 1, i);
            return n;
        }

        // y = clamp((W x + sign * (A (B^T x) >> shift)) >> out_shift)
        void forward(const Act *x, Act *y, const LowRank *n, int sign, int R, int shift) const
        {
            std::array<Acc, kMaxRank> z{};
            if (n)
                for (int c = 0; c < in; ++c)
                    for (int k = 0; k < R; ++k)
                        z[k] += n->B[size_t(c) * R + k] * x[c];

            for (int r = 0; r < out; ++r)
            {
                const TWeight *row = &w[size_t(r) * in];
                Acc acc = 0;
                for (int c = 0; c < in; ++c)
                    acc += row[c].value() * x[c]; // value is -1, 0 or +1
                if (n)
                {
                    Acc p = 0;
                    for (int k = 0; k < R; ++k)
                        p += n->A[size_t(r) * R + k] * z[k];
                    acc += sign * (p >> shift);
                }
                y[r] = Act(std::clamp(acc >> out_shift, Acc(-127), Acc(127)));
            }
        }
    };

    // ================================================================ 6. Model
    template <class Fn>
    void parallel_for(size_t n, int threads, Fn fn)
    {
        const size_t t_count = std::max<size_t>(1, std::min<size_t>(size_t(threads), n));
        if (t_count == 1)
        {
            for (size_t i = 0; i < n; ++i)
                fn(i);
            return;
        }
        std::vector<std::thread> pool;
        for (size_t t = 0; t < t_count; ++t)
            pool.emplace_back([&, t]
                              { for (size_t i = t; i < n; i += t_count) fn(i); });
        for (auto &th : pool)
            th.join();
    }

    // A ternary MLP: Dense -> ReLU -> ... -> Dense
    class Model
    {
    public:
        int rank = 2;    // EGGROLL perturbation rank (1..8)
        int shift = 2;   // perturbation scale: sigma = 2^-shift
        int threads = 0; // 0 = all cores
        Plasticity plasticity;

        Model(std::vector<int> sizes, uint64_t seed) : sizes_(std::move(sizes))
        {
            if (sizes_.size() < 2)
                throw std::invalid_argument("need at least input and output sizes");
            std::mt19937_64 rng(seed);
            for (size_t i = 0; i + 1 < sizes_.size(); ++i)
            {
                layers_.emplace_back(sizes_[i], sizes_[i + 1], uint32_t(i));
                for (TWeight &w : layers_.back().w)
                {                                                  // random trits, held loosely:
                    const Trit t = to_trit(int(rng() % 3) - 1);    // counter sits at the edge of the
                    w.set_ternary(t);                              // zero band, so nothing starts out
                    w.set_counter(to_int(t) * plasticity.zero_at); // looking consolidated
                }
            }
        }

        const std::vector<int> &sizes() const { return sizes_; }
        int in_size() const { return sizes_.front(); }
        int out_size() const { return sizes_.back(); }
        std::vector<TWeight> &weights(size_t layer) { return layers_.at(layer).w; }

        // x: [batch, in]  ->  y: [batch, out]
        void forward(const Act *x, size_t batch, Act *y) const
        {
            parallel_for(batch, nthreads(), [&](size_t b)
                         { run(x + b * in_size(), y + b * out_size(), nullptr, 0); });
        }

        // out: [pairs, 2, batch, out]   index 0 = +perturbation, 1 = -perturbation
        void evaluate(const Act *x, size_t batch, const uint64_t *seeds, size_t pairs, Act *y) const
        {
            check_rank();
            parallel_for(pairs * 2, nthreads(), [&](size_t m)
                         {
            const size_t pair = m / 2;
            const int    sign = (m % 2 == 0) ? 1 : -1;
            std::vector<LowRank> n;
            for (const Dense& d : layers_) n.push_back(d.noise_for(seeds[pair], rank));
            for (size_t b = 0; b < batch; ++b)
                run(x + b * in_size(), y + (m * batch + b) * out_size(), &n, sign); });
        }

        // votes[i] in {-1, 0, +1}: did pair i's + side beat its - side?
        // Each weight's vote is the sign of sum_i votes[i] * (A_i B_i^T)[r, c].
        // Returns the number of weights whose trit changed.
        size_t apply(const uint64_t *seeds, const int8_t *votes, size_t pairs)
        {
            check_rank();
            const int R = rank;
            size_t flips = 0;
            for (Dense &d : layers_)
            {
                std::vector<LowRank> n; // decisive members, vote folded into A
                for (size_t i = 0; i < pairs; ++i)
                {
                    if (votes[i] == 0)
                        continue;
                    n.push_back(d.noise_for(seeds[i], R));
                    for (int8_t &a : n.back().A)
                        a = int8_t(a * votes[i]);
                }
                if (n.empty())
                    continue;

                int min_vote = plasticity.min_vote; // noise-only total has std ~ sqrt(n R) / 2
                if (min_vote < 0)
                    for (min_vote = 1; 4 * min_vote * min_vote < int(n.size()) * R; ++min_vote)
                    {
                    }

                const uint64_t key = splitmix64(seeds[0] ^ (uint64_t(d.id) << 40));
                std::vector<size_t> row_flips(size_t(d.out), 0);
                parallel_for(size_t(d.out), nthreads(), [&](size_t r)
                             {
                for (int c = 0; c < d.in; ++c) {
                    int total = 0;
                    for (const LowRank& m : n)
                        for (int k = 0; k < R; ++k)
                            total += m.A[r * R + k] * m.B[size_t(c) * R + k];
                    if (std::abs(total) < min_vote) continue;
                    const size_t i = r * size_t(d.in) + size_t(c);
                    const float coin = float(splitmix64(key ^ i) >> 40) * 0x1.0p-24f;
                    row_flips[r] += plastic_update(d.w[i], to_trit(total), plasticity, coin);
                } });
                for (size_t f : row_flips)
                    flips += f;
            }
            return flips;
        }

    private:
        int nthreads() const { return threads > 0 ? threads : int(std::max(1u, std::thread::hardware_concurrency())); }
        void check_rank() const
        {
            if (rank < 1 || rank > kMaxRank)
                throw std::invalid_argument("rank must be 1..8");
        }

        // One example through every layer, ReLU between layers.
        void run(const Act *x, Act *y, const std::vector<LowRank> *n, int sign) const
        {
            const int widest = *std::max_element(sizes_.begin(), sizes_.end());
            std::vector<Act> a(x, x + in_size());
            std::vector<Act> b(static_cast<size_t>(widest));
            for (size_t l = 0; l < layers_.size(); ++l)
            {
                layers_[l].forward(a.data(), b.data(), n ? &(*n)[l] : nullptr, sign, rank, shift);
                const int width = layers_[l].out;
                if (l + 1 < layers_.size())
                    for (int i = 0; i < width; ++i)
                        b[size_t(i)] = std::max<Act>(b[size_t(i)], 0);
                a.assign(b.begin(), b.begin() + width);
            }
            std::copy(a.begin(), a.end(), y);
        }

        std::vector<int> sizes_;
        std::vector<Dense> layers_;
    };

} // namespace merlin

// ================================================================ 7. Python bindings
#ifdef MERLIN_PYTHON
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace merlin;

template <class T, size_t N>
using In = nb::ndarray<const T, nb::ndim<N>, nb::c_contig, nb::device::cpu>;

template <class T>
static nb::ndarray<nb::numpy, T> new_array(std::initializer_list<size_t> shape)
{
    size_t n = 1;
    for (size_t s : shape)
        n *= s;
    T *data = new T[n]();
    nb::capsule owner(data, [](void *p) noexcept
                      { delete[] static_cast<T *>(p); });
    return nb::ndarray<nb::numpy, T>(data, shape, owner);
}

static void check_input(const Model &m, const In<int8_t, 2> &x)
{
    if (int(x.shape(1)) != m.in_size())
        throw std::invalid_argument("x must be [batch, in_size]");
}

NB_MODULE(_merlin, mod)
{
    mod.doc() = "Merlin core: ternary network with in-place plastic weights";

    nb::enum_<Rule>(mod, "Rule")
        .value("Counter", Rule::Counter)
        .value("Meta", Rule::Meta);

    nb::class_<Plasticity>(mod, "Plasticity")
        .def(nb::init<>())
        .def_rw("rule", &Plasticity::rule)
        .def_rw("flip_at", &Plasticity::flip_at)
        .def_rw("zero_at", &Plasticity::zero_at)
        .def_rw("min_vote", &Plasticity::min_vote)
        .def_rw("meta", &Plasticity::meta);

    nb::class_<Model>(mod, "Model")
        .def(nb::init<std::vector<int>, uint64_t>(), nb::arg("sizes"), nb::arg("seed") = 1)
        .def_rw("rank", &Model::rank)
        .def_rw("shift", &Model::shift)
        .def_rw("threads", &Model::threads)
        .def_rw("plasticity", &Model::plasticity)
        .def_prop_ro("sizes", &Model::sizes)

        .def("forward", [](const Model &m, In<int8_t, 2> x)
             {
            check_input(m, x);
            auto y = new_array<int8_t>({x.shape(0), size_t(m.out_size())});
            { nb::gil_scoped_release nogil; m.forward(x.data(), x.shape(0), y.data()); }
            return y; }, nb::arg("x"), "x int8 [batch, in] -> int8 [batch, out]")

        .def("evaluate", [](const Model &m, In<int8_t, 2> x, In<uint64_t, 1> seeds)
             {
            check_input(m, x);
            auto y = new_array<int8_t>({seeds.shape(0), 2, x.shape(0), size_t(m.out_size())});
            { nb::gil_scoped_release nogil; m.evaluate(x.data(), x.shape(0), seeds.data(), seeds.shape(0), y.data()); }
            return y; }, nb::arg("x"), nb::arg("seeds"), "-> int8 [pairs, 2 (+/-), batch, out]")

        .def("apply", [](Model &m, In<uint64_t, 1> seeds, In<int8_t, 1> votes)
             {
            if (seeds.shape(0) != votes.shape(0)) throw std::invalid_argument("one vote per seed");
            nb::gil_scoped_release nogil;
            return m.apply(seeds.data(), votes.data(), seeds.shape(0)); }, nb::arg("seeds"), nb::arg("votes"), "votes int8 in {-1,0,1} -> number of flipped weights")

        .def("get_weights", [](Model &m, size_t layer)
             {
            auto& w = m.weights(layer);
            auto out = new_array<uint8_t>({size_t(m.sizes().at(layer + 1)), size_t(m.sizes().at(layer))});
            for (size_t i = 0; i < w.size(); ++i) out.data()[i] = w[i].raw_;
            return out; }, nb::arg("layer"), "raw weight bytes [out, in]: counter << 2 | trit code")

        .def("set_weights", [](Model &m, size_t layer, In<uint8_t, 2> raw)
             {
            auto& w = m.weights(layer);
            if (raw.size() != w.size()) throw std::invalid_argument("shape mismatch");
            for (size_t i = 0; i < w.size(); ++i) w[i].raw_ = raw.data()[i]; }, nb::arg("layer"), nb::arg("raw"));
}
#endif
