// M1-17: RAII and the standard containers. No manual new/delete anywhere.
#include <algorithm>
#include <cassert>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// A minimal RAII type: the constructor acquires, the destructor releases.
class Slot {
public:
    explicit Slot(int& in_use) : in_use_(in_use) { ++in_use_; }
    ~Slot() { --in_use_; }
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;

private:
    int& in_use_;
};

void work(int& in_use, bool fail) {
    Slot slot(in_use);
    if (fail) throw std::runtime_error("failed while holding the slot");
}

std::vector<std::pair<std::string, int>> top_words(const std::string& text, std::size_t k) {
    std::unordered_map<std::string, int> counts; // average O(1) insert and lookup
    std::istringstream stream(text);
    for (std::string word; stream >> word;) ++counts[word];

    std::vector<std::pair<std::string, int>> ranked(counts.begin(), counts.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    if (ranked.size() > k) ranked.resize(k);
    return ranked; // moved to the caller; `counts` and `stream` clean up themselves
}

int main() {
    std::cout << "word counts:";
    const auto ranked = top_words("the cat and the dog and the bird", 2);
    for (const auto& entry : ranked) std::cout << ' ' << entry.first << '=' << entry.second;
    std::cout << '\n';
    assert(ranked[0].first == "the" && ranked[0].second == 3);

    std::cout << "vector growth (size:capacity):";
    std::vector<int> v;
    std::size_t reallocations = 0;
    for (int i = 0; i < 1000; ++i) {
        const auto capacity = v.capacity();
        v.push_back(i);
        if (v.capacity() != capacity) {
            ++reallocations;
            std::cout << ' ' << v.size() << ':' << v.capacity();
        }
    }
    std::cout << "\n1000 push_backs caused " << reallocations << " reallocations\n";
    std::vector<int> reserved;
    reserved.reserve(1000);
    const int* data = reserved.data();
    for (int i = 0; i < 1000; ++i) reserved.push_back(i);
    assert(reserved.data() == data); // reserve() up front: none

    int in_use = 0;
    work(in_use, false);
    try {
        work(in_use, true);
    } catch (const std::runtime_error& error) {
        std::cout << "caught: " << error.what() << '\n';
    }
    std::cout << "slots still in use after a normal return and an exception: " << in_use << '\n';
    assert(in_use == 0);
}
