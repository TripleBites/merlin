#include <iostream>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

using Act = int8_t;  // activations
using Acc = int32_t; // accumulators

// ================================================================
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

// ================================================================
// bits [7..2] signed counter (-32..31), bits [1..0] Trit
class Weight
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
static_assert(sizeof(Weight) == 1);

int main()
{
    std::cout << "Hello, World!" << std::endl;
    return 0;
}
