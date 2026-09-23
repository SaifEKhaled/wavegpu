#pragma once

#include <map>
#include <string>
#include <vector>

namespace wave {

void write_raw(const std::string& path, const std::vector<float>& a);

// Tiny flat JSON writer: values are written verbatim if they look numeric,
// quoted otherwise. Enough for run metadata that Python reads back.
void write_meta(const std::string& path, const std::map<std::string, std::string>& kv);

void make_dirs(const std::string& path);

// Minimal "--key value" / "--flag" parser.
class Args {
public:
    Args(int argc, char** argv, int first);

    bool has(const std::string& k) const { return kv_.count(k) > 0; }
    std::string get(const std::string& k, const std::string& def) const;
    double num(const std::string& k, double def) const;
    int integer(const std::string& k, int def) const;
    bool flag(const std::string& k) const { return has(k); }

private:
    std::map<std::string, std::string> kv_;
};

}  // namespace wave
