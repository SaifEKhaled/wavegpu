#include "wave/io.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace wave {

void write_raw(const std::string& path, const std::vector<float>& a) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(a.data()),
            static_cast<std::streamsize>(a.size() * sizeof(float)));
}

static bool looks_numeric(const std::string& s) {
    if (s.empty()) return false;
    char* end = nullptr;
    std::strtod(s.c_str(), &end);
    return end && *end == '\0';
}

void write_meta(const std::string& path, const std::map<std::string, std::string>& kv) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << "{\n";
    std::size_t n = 0;
    for (const auto& [k, v] : kv) {
        f << "  \"" << k << "\": ";
        if (looks_numeric(v)) f << v;
        else f << '"' << v << '"';
        f << (++n < kv.size() ? ",\n" : "\n");
    }
    f << "}\n";
}

void make_dirs(const std::string& path) { std::filesystem::create_directories(path); }

Args::Args(int argc, char** argv, int first) {
    for (int i = first; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--", 0) != 0) throw std::invalid_argument("unexpected argument: " + a);
        a = a.substr(2);
        if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
            kv_[a] = argv[++i];
        else
            kv_[a] = "1";
    }
}

std::string Args::get(const std::string& k, const std::string& def) const {
    auto it = kv_.find(k);
    return it == kv_.end() ? def : it->second;
}

double Args::num(const std::string& k, double def) const {
    auto it = kv_.find(k);
    return it == kv_.end() ? def : std::stod(it->second);
}

int Args::integer(const std::string& k, int def) const {
    auto it = kv_.find(k);
    return it == kv_.end() ? def : std::stoi(it->second);
}

}  // namespace wave
