// Independent exhaustive check for the signed nine-bit slope lemma.
// c++ -std=c++17 -O2 independent.cpp -o independent && ./independent
//
// Reflect and interchange the two coordinates so that A >= B > 0.
// A zero coefficient would force a single integer coordinate to have
// span >= 2*M, since the alphabet contains both 0 and 1.
//
// For P(h) = (u(h),v(h)), some 2*P(2^j)-P(2^(j+1))-P(0) is nonzero:
// otherwise P(2^17)-P(0) = 2^17*(P(1)-P(0)), impossible in the box.
// This kernel vector has component magnitudes <= 2*D. Its primitive
// normal (a,b) therefore has 1 <= b <= a <= 2*D. Evaluating at 1 and
// subtracting the value at 0 gives (A,B)=(a/c,b/c), c a positive
// integer. The span bound is 2*M*c <= D*(a+b).

#include <algorithm>
#include <array>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

constexpr int D = 511, M = 229376;

std::vector<int> alphabet() {
    std::vector<int> s;
    // Nonnegative E4M3FN bit patterns in descending magnitude.
    for (int code = 126; code > 0; --code) {
        const int e = code / 8;
        const int h = e ? (8 + code % 8) << (e - 1) : code;
        s.push_back(-h);
        s.push_back(h);
    }
    s.push_back(0);
    if (s.size() != 253 || s[0] != -M || s[1] != M)
        throw std::logic_error("alphabet mismatch");
    for (int j = 0; j <= 17; ++j)
        if (std::find(s.begin(), s.end(), 1 << j) == s.end())
            throw std::logic_error("missing power of two");
    return s;
}

struct Range {
    int lo = 0, hi = -1;
};

struct Count {
    int residues = 0, intercepts = 0;
};

Count intersect(int a, int b, int c, const std::vector<int>& s) {
    // Construct R = {a*u+b*v : 0 <= u,v <= D}. A fixed v contributes
    // the entire step-a progression from b*v through b*v+a*D.
    // Two rows in the same residue have consecutive starts a*b apart
    // (gcd(a,b)=1). Such rows can coexist only for a <= D, hence
    // b <= D, so they overlap. Check this invariant during merging.
    std::array<Range, 2*D> rows{};
    for (int v = 0; v <= D; ++v) {
        const int start = b*v;
        auto& row = rows[start % a];
        if (row.hi < 0) row.lo = start;
        else if (start > row.hi) throw std::logic_error("gap in row");
        row.hi = start + a*D;
    }

    // t = a*u(-M)+b*v(-M) is feasible exactly when t+c*(h+M) is
    // in R for every h. For t in residue r, the translated rows have
    // the same step and residue after shifting back, so intersect
    // the inclusive endpoints directly. Count each t exactly once.
    Count result;
    for (int r = 0; r < a; ++r) {
        auto [lo, hi] = rows[r];
        if (lo > hi) continue;
        for (int h : s) {
            const int d = c*(h+M);
            const auto& row = rows[(r+d) % a];
            lo = std::max(lo, row.lo-d);
            hi = std::min(hi, row.hi-d);
            if (lo > hi) break;
        }
        if (lo <= hi) {
            ++result.residues;
            result.intercepts += 1 + (hi-lo)/a;
        }
    }
    return result;
}

int main() {
    const auto s = alphabet();
    int tested = 0, slopes = 0, residue_count = 0, intercept_count = 0;
    bool bounded = true;
    std::cout << "a b c residues intercepts\n";
    for (int a = 1; a <= 2*D; ++a) {
        for (int b = 1; b <= a; ++b) {
            if (std::gcd(a,b) != 1) continue;
            for (int c = 1; 2*M*c <= D*(a+b); ++c) {
                ++tested;
                const auto count = intersect(a,b,c,s);
                if (!count.intercepts) continue;
                ++slopes;
                residue_count += count.residues;
                intercept_count += count.intercepts;
                bounded &= (399 <= b && a <= 519 && c == 1);
                std::cout << a << ' ' << b << ' ' << c << ' '
                          << count.residues << ' ' << count.intercepts << '\n';
            }
        }
    }
    std::cout << "tested=" << tested << " slopes=" << slopes
              << " residues=" << residue_count << " intercepts=" << intercept_count << '\n';
    const bool verified = bounded && tested == 204916 && slopes == 18
                         && residue_count == 259 && intercept_count == 2800;
    return verified ? 0 : 1;
}
