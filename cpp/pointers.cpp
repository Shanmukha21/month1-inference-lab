// M1-16: value, pointer, reference, const reference and object lifetime.
#include <cassert>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

struct Tracer {
    explicit Tracer(std::string n) : name(std::move(n)) { std::cout << "  + " << name << " constructed\n"; }
    ~Tracer() { std::cout << "  - " << name << " destroyed\n"; }
    Tracer(const Tracer&) = delete;
    Tracer& operator=(const Tracer&) = delete;
    std::string name;
};

int by_value(int x) { x += 1; return x; }   // changes a private copy
void by_pointer(int* x) { if (x) *x += 1; } // may be null, so check it
void by_reference(int& x) { x += 1; }      // always names an existing object
std::size_t by_const_reference(const std::string& s) { return s.size(); } // no copy, read-only

// Dangling reference: `local` dies when the function returns, so the caller would
// hold a reference to an object that no longer exists. Kept as a comment because
// using the result is undefined behaviour (-Wall reports it: -Wreturn-local-addr
// in GCC, -Wreturn-stack-address in clang).
//
//   const std::string& dangling() { std::string local = "gone"; return local; }

std::string safe() { std::string local = "moved out to the caller"; return local; }

int main() {
    std::cout << "1. value / pointer / reference\n";
    int n = 10;
    assert(by_value(n) == 11);
    assert(n == 10);
    by_pointer(&n);
    assert(n == 11);
    by_pointer(nullptr);
    by_reference(n);
    assert(n == 12);

    int other = 99;
    int* p = &n;
    p = &other;      // a pointer can be re-aimed; n is untouched
    assert(*p == 99 && n == 12);
    int& r = n;
    r = other;       // a reference cannot be: this assigns 99 *into* n
    assert(&r == &n && n == 99);
    std::cout << "  &n == &r: " << (&n == &r) << ", p == &other: " << (p == &other) << "\n";

    std::cout << "2. const reference\n  size without a copy: " << by_const_reference("hello") << "\n";

    std::cout << "3. automatic (stack) lifetime ends at the closing brace\n";
    {
        Tracer first("stack-first");
        Tracer second("stack-second");
    } // destroyed in reverse order of construction

    std::cout << "4. dynamic (heap) lifetime is owned by a stack object\n";
    std::unique_ptr<Tracer> outer;
    {
        auto inner = std::make_unique<Tracer>("heap");
        outer = std::move(inner); // ownership moves, the object does not
        assert(inner == nullptr);
    }
    std::cout << "  still alive after the inner scope: " << outer->name << "\n";
    outer.reset();

    std::cout << "5. invalidation: growing a vector moves its elements\n";
    std::vector<int> v{1, 2, 3};
    const int* before = v.data();
    v.reserve(v.capacity() + 1);
    std::cout << "  storage moved: " << (before != v.data())
              << " (a reference taken before the growth would now dangle)\n";

    std::cout << "6. " << safe() << "\n";
}
