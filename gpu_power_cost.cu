// gpu_power_cost.cu - real-time GPU power monitor that accumulates the electricity cost in UAH.
//
// GPUs are enumerated with the CUDA Runtime API (indices match CUDA applications and
// CUDA_VISIBLE_DEVICES is honoured) and matched to NVML, which ships with the CUDA Toolkit,
// by PCI bus ID. Energy comes from the NVML hardware energy counter (Volta and newer) or, as a
// fallback, from integrating the sampled board power over time. Only device queries are made
// and no CUDA context is created, so the monitor does not wake up the GPUs it measures.
//
// Build:
//   Windows: build.bat
//            (or, with cl.exe on PATH: nvcc -O2 -std=c++17 gpu_power_cost.cu -o gpu_power_cost.exe -lnvml)
//   Linux:   nvcc -O2 -std=c++17 gpu_power_cost.cu -o gpu_power_cost -L/usr/local/cuda/lib64/stubs -lnvidia-ml
//
// Run "gpu_power_cost --help" for the options.

#ifdef _WIN32
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#include <cuda_runtime.h>
#include <nvml.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using WallClock = std::chrono::system_clock;

constexpr double kJoulesPerKwh = 3.6e6;
constexpr double kDefaultTariff = 4.32;  // UAH/kWh, Ukrainian household tariff set on 2024-06-01

enum class Method { Auto, Energy, Power };

struct Options {
    double tariff = kDefaultTariff;  // UAH/kWh; the day zone when two-zone billing is on
    double nightTariff = -1.0;       // UAH/kWh; negative means single-zone billing
    int nightStart = 23;             // night zone is [nightStart, nightEnd) in local hours
    int nightEnd = 7;
    std::vector<int> devices;        // CUDA device indices; empty means all
    int intervalMs = 1000;
    double durationSec = 0.0;        // 0 means until Ctrl+C
    Method method = Method::Auto;
    std::string logPath;
    bool quiet = false;

    bool twoZone() const { return nightTariff >= 0.0; }
};

struct Gpu {
    int index = 0;  // CUDA device index
    nvmlDevice_t nvml{};
    std::string name;
    std::string info;
    double limitW = NAN;
    bool hasPower = false;   // nvmlDeviceGetPowerUsage works
    bool useEnergy = false;  // integrate with the hardware energy counter

    Clock::time_point lastT;         // time of the last reading that fed the integration
    unsigned long long lastMj = 0;   // energy counter at lastT
    bool haveMj = false;
    double integW = NAN;             // power at lastT when integrating power samples
    double powerW = NAN;             // latest power reading, NaN if unavailable
    double peakW = NAN;
    double energyJ[2] = {0.0, 0.0};  // [0] day or single zone, [1] night zone
    unsigned errors = 0;
    nvmlReturn_t lastError = NVML_SUCCESS;

    double totalJ() const { return energyJ[0] + energyJ[1]; }
};

std::atomic<bool> g_stop{false};

void onSignal(int) { g_stop = true; }

// ---------------------------------------------------------------------------------------------
// Formatting

std::string strf(const char* fmt, ...) {
    va_list args, copy;
    va_start(args, fmt);
    va_copy(copy, args);
    const int n = std::vsnprintf(nullptr, 0, fmt, args);
    va_end(args);
    std::string s(n > 0 ? static_cast<size_t>(n) : 0, '\0');
    if (n > 0) std::vsnprintf(&s[0], s.size() + 1, fmt, copy);
    va_end(copy);
    return s;
}

std::string fmtHms(double seconds) {
    const long long s = static_cast<long long>(seconds);
    return strf("%02lld:%02lld:%02lld", s / 3600, s / 60 % 60, s % 60);
}

std::string fmtWatts(double w) { return std::isnan(w) ? "-" : strf("%.1f W", w); }

std::string fmtEnergy(double joules) {
    const double wh = joules / 3600.0;
    return wh < 1000.0 ? strf("%.2f Wh", wh) : strf("%.3f kWh", wh / 1000.0);
}

std::string fmtUah(double uah) { return strf("%.4f UAH", uah); }

std::tm toLocalTime(std::time_t t) {
    std::tm lt{};
#ifdef _WIN32
    localtime_s(&lt, &t);
#else
    localtime_r(&t, &lt);
#endif
    return lt;
}

std::string localTimestamp(WallClock::time_point tp) {
    const std::tm lt = toLocalTime(WallClock::to_time_t(tp));
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%d %H:%M:%S", &lt);
    const long long ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(tp.time_since_epoch()).count() % 1000;
    return strf("%s.%03lld", buf, ms);
}

// ---------------------------------------------------------------------------------------------
// Billing

// 0 for the day (or single) zone, 1 for the night zone.
int zoneAt(const Options& o, std::time_t t) {
    if (!o.twoZone()) return 0;
    const int h = toLocalTime(t).tm_hour;
    const bool night = o.nightStart < o.nightEnd ? (h >= o.nightStart && h < o.nightEnd)
                                                 : (h >= o.nightStart || h < o.nightEnd);
    return night ? 1 : 0;
}

double tariffOf(const Options& o, int zone) { return zone == 1 ? o.nightTariff : o.tariff; }

double costOf(const Options& o, const double energyJ[2]) {
    return (energyJ[0] * o.tariff + energyJ[1] * std::max(o.nightTariff, 0.0)) / kJoulesPerKwh;
}

// ---------------------------------------------------------------------------------------------
// Command line

void printUsage() {
    std::printf(
        "Usage: gpu_power_cost [options]\n"
        "\n"
        "Measures GPU board power in real time (NVML) and accumulates its electricity cost in UAH.\n"
        "Press Ctrl+C to stop and print the summary.\n"
        "\n"
        "Billing:\n"
        "  -t, --tariff UAH        price of 1 kWh (default %g)\n"
        "  -n, --night-tariff UAH  price of 1 kWh in the night zone; enables two-zone billing\n"
        "      --night-hours H-H   night zone in local time, 24-hour clock (default 23-7)\n"
        "                          Prices accept a decimal point or comma: 4.32 or 4,32.\n"
        "\n"
        "Sampling:\n"
        "  -d, --device LIST       CUDA device indices such as 0 or 0,2, or all (default all)\n"
        "  -i, --interval MS       sampling interval, 50..3600000 ms (default 1000)\n"
        "  -s, --duration SEC      stop after SEC seconds (default: run until Ctrl+C)\n"
        "  -m, --method M          how energy is accumulated (default auto):\n"
        "                            energy  NVML hardware energy counter (Volta and newer)\n"
        "                            power   integrate the sampled power over time\n"
        "                            auto    energy where supported, otherwise power\n"
        "\n"
        "Output:\n"
        "  -l, --log FILE          append one CSV row per GPU and sample to FILE\n"
        "  -q, --quiet             print only the final summary\n"
        "  -h, --help              show this help\n"
        "\n"
        "Examples:\n"
        "  gpu_power_cost -t 4.32\n"
        "  gpu_power_cost -t 4.32 -n 2.16 --night-hours 23-7\n"
        "  gpu_power_cost -d 0 -i 500 -s 3600 -l power.csv\n",
        kDefaultTariff);
}

bool parseNumber(const char* s, double& out) {
    std::string text(s);
    std::replace(text.begin(), text.end(), ',', '.');
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(text.c_str(), &end);
    if (text.empty() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool parseInt(const char* s, long lo, long hi, int& out) {
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE || v < lo || v > hi) return false;
    out = static_cast<int>(v);
    return true;
}

bool parseDevices(const char* s, std::vector<int>& out) {
    out.clear();
    if (std::strcmp(s, "all") == 0) return true;
    const std::string list(s);
    for (size_t pos = 0;;) {
        const size_t comma = list.find(',', pos);
        const std::string item = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        int index = 0;
        if (!parseInt(item.c_str(), 0, 1023, index)) return false;
        if (std::find(out.begin(), out.end(), index) != out.end()) return false;
        out.push_back(index);
        if (comma == std::string::npos) return true;
        pos = comma + 1;
    }
}

bool parseHours(const char* s, int& start, int& end) {
    const char* dash = std::strchr(s, '-');
    if (!dash) return false;
    const std::string first(s, dash), second(dash + 1);
    return parseInt(first.c_str(), 0, 23, start) && parseInt(second.c_str(), 0, 23, end) && start != end;
}

enum class Parse { Run, Exit, Error };

Parse usageError(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::fputs("error: ", stderr);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fputs("\nTry 'gpu_power_cost --help' for more information.\n", stderr);
    return Parse::Error;
}

Parse parseArgs(int argc, char** argv, Options& o) {
    bool nightHoursGiven = false;
    for (int i = 1; i < argc; ++i) {
        std::string name = argv[i];
        std::string inlineValue;
        bool hasInline = false;
        const size_t eq = name.find('=');
        if (name.compare(0, 2, "--") == 0 && eq != std::string::npos) {
            inlineValue = name.substr(eq + 1);
            name.resize(eq);
            hasInline = true;
        }
        const auto is = [&](const char* shortName, const char* longName) {
            return name == shortName || name == longName;
        };
        const char* v = nullptr;
        const auto takeValue = [&] {
            if (hasInline) v = inlineValue.c_str();
            else if (i + 1 < argc) v = argv[++i];
            return v != nullptr && *v != '\0';
        };
        const auto missingValue = [&] { return usageError("option '%s' requires a value", name.c_str()); };
        const auto unexpectedValue = [&] { return usageError("option '%s' does not take a value", name.c_str()); };

        if (is("-h", "--help")) {
            if (hasInline) return unexpectedValue();
            printUsage();
            return Parse::Exit;
        } else if (is("-q", "--quiet")) {
            if (hasInline) return unexpectedValue();
            o.quiet = true;
        } else if (is("-t", "--tariff")) {
            if (!takeValue()) return missingValue();
            if (!parseNumber(v, o.tariff) || o.tariff < 0.0)
                return usageError("invalid tariff '%s': expected a price in UAH per kWh", v);
        } else if (is("-n", "--night-tariff")) {
            if (!takeValue()) return missingValue();
            if (!parseNumber(v, o.nightTariff) || o.nightTariff < 0.0)
                return usageError("invalid night tariff '%s': expected a price in UAH per kWh", v);
        } else if (name == "--night-hours") {
            if (!takeValue()) return missingValue();
            if (!parseHours(v, o.nightStart, o.nightEnd))
                return usageError("invalid night hours '%s': expected START-END in hours, e.g. 23-7", v);
            nightHoursGiven = true;
        } else if (is("-d", "--device")) {
            if (!takeValue()) return missingValue();
            if (!parseDevices(v, o.devices))
                return usageError("invalid device list '%s': expected distinct indices such as 0 or 0,2, or all", v);
        } else if (is("-i", "--interval")) {
            if (!takeValue()) return missingValue();
            if (!parseInt(v, 50, 3600000, o.intervalMs))
                return usageError("invalid interval '%s': expected 50..3600000 milliseconds", v);
        } else if (is("-s", "--duration")) {
            if (!takeValue()) return missingValue();
            if (!parseNumber(v, o.durationSec) || o.durationSec <= 0.0 || o.durationSec > 1e9)
                return usageError("invalid duration '%s': expected a positive number of seconds", v);
        } else if (is("-m", "--method")) {
            if (!takeValue()) return missingValue();
            if (std::strcmp(v, "auto") == 0) o.method = Method::Auto;
            else if (std::strcmp(v, "energy") == 0) o.method = Method::Energy;
            else if (std::strcmp(v, "power") == 0) o.method = Method::Power;
            else return usageError("invalid method '%s': expected energy, power or auto", v);
        } else if (is("-l", "--log")) {
            if (!takeValue()) return missingValue();
            o.logPath = v;
        } else {
            return usageError("unknown option '%s'", argv[i]);
        }
    }
    if (nightHoursGiven && !o.twoZone()) return usageError("--night-hours requires --night-tariff");
    return Parse::Run;
}

// ---------------------------------------------------------------------------------------------
// Terminal output

// Redraws a block of lines in place when stdout is an interactive terminal.
class Terminal {
public:
    Terminal() {
#ifdef _WIN32
        out_ = GetStdHandle(STD_OUTPUT_HANDLE);
        if (out_ != INVALID_HANDLE_VALUE && GetConsoleMode(out_, &savedMode_)) {
            if (savedMode_ & ENABLE_VIRTUAL_TERMINAL_PROCESSING)
                live_ = true;
            else
                live_ = restore_ = SetConsoleMode(out_, savedMode_ | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
        }
#else
        const char* term = std::getenv("TERM");
        live_ = isatty(STDOUT_FILENO) && !(term && std::strcmp(term, "dumb") == 0);
#endif
    }
    ~Terminal() {
#ifdef _WIN32
        if (restore_) SetConsoleMode(out_, savedMode_);
#endif
    }
    Terminal(const Terminal&) = delete;
    Terminal& operator=(const Terminal&) = delete;

    bool live() const { return live_; }

    // Replaces the previously drawn lines. Lines are clipped to the window width so that nothing
    // wraps and moving the cursor back up by the line count stays exact.
    void redraw(const std::vector<std::string>& lines) {
        std::string out;
        if (drawn_ > 0) out += strf("\x1b[%dF", drawn_);
        const size_t width = columns();
        for (const std::string& line : lines) {
            out += "\x1b[2K";
            out.append(line, 0, width > 1 ? std::min(line.size(), width - 1) : line.size());
            out += '\n';
        }
        drawn_ = static_cast<int>(lines.size());
        std::fwrite(out.data(), 1, out.size(), stdout);
        std::fflush(stdout);
    }

private:
    size_t columns() const {
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO info;
        if (GetConsoleScreenBufferInfo(out_, &info))
            return static_cast<size_t>(info.srWindow.Right - info.srWindow.Left + 1);
#else
        winsize ws{};
        if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) return ws.ws_col;
#endif
        return 0;  // unknown: do not clip
    }

    bool live_ = false;
    int drawn_ = 0;
#ifdef _WIN32
    HANDLE out_ = INVALID_HANDLE_VALUE;
    DWORD savedMode_ = 0;
    bool restore_ = false;
#endif
};

std::string tableHeader() {
    return strf("%4s %9s %7s %9s %9s %14s %14s", "GPU", "Power", "%Limit", "Average", "Peak", "Energy", "Cost");
}

std::string tableRow(const std::string& label, double powerW, double limitW, double avgW, double peakW,
                     double energyJ, double costUah) {
    const std::string share =
        std::isnan(powerW) || !(limitW > 0.0) ? "-" : strf("%.0f%%", 100.0 * powerW / limitW);
    return strf("%4s %9s %7s %9s %9s %14s %14s", label.c_str(), fmtWatts(powerW).c_str(), share.c_str(),
                fmtWatts(avgW).c_str(), fmtWatts(peakW).c_str(), fmtEnergy(energyJ).c_str(),
                fmtUah(costUah).c_str());
}

// One row per GPU plus a total row when several GPUs are monitored.
std::vector<std::string> tableRows(const Options& o, const std::vector<Gpu>& gpus, double elapsed) {
    std::vector<std::string> rows;
    double powerW = NAN, energyJ = 0.0, cost = 0.0;
    for (const Gpu& g : gpus) {
        rows.push_back(tableRow(std::to_string(g.index), g.powerW, g.limitW,
                                elapsed > 0.0 ? g.totalJ() / elapsed : NAN, g.peakW, g.totalJ(),
                                costOf(o, g.energyJ)));
        if (!std::isnan(g.powerW)) powerW = std::isnan(powerW) ? g.powerW : powerW + g.powerW;
        energyJ += g.totalJ();
        cost += costOf(o, g.energyJ);
    }
    if (gpus.size() > 1)
        rows.push_back(tableRow("all", powerW, NAN, elapsed > 0.0 ? energyJ / elapsed : NAN, NAN, energyJ, cost));
    return rows;
}

std::string statusLine(const Options& o, const std::vector<Gpu>& gpus, double elapsed, int zone) {
    double powerW = 0.0;
    for (const Gpu& g : gpus)
        if (!std::isnan(g.powerW)) powerW += g.powerW;
    const double tariff = tariffOf(o, zone);
    const char* zoneName = !o.twoZone() ? "" : zone == 1 ? "night " : "day ";
    return strf("Elapsed %s | %stariff %g UAH/kWh | now %.3f UAH/h", fmtHms(elapsed).c_str(), zoneName, tariff,
                powerW / 1000.0 * tariff);
}

void printHeader(const Options& o, const std::vector<Gpu>& gpus) {
    char driver[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE] = "unknown";
    nvmlSystemGetDriverVersion(driver, sizeof driver);
    int runtime = 0;
    cudaRuntimeGetVersion(&runtime);
    std::printf("GPU power cost monitor | driver %s | CUDA runtime %d.%d\n", driver, runtime / 1000,
                runtime % 1000 / 10);
    for (const Gpu& g : gpus)
        std::printf("  GPU %d: %s (%s), power limit %s, %s\n", g.index, g.name.c_str(), g.info.c_str(),
                    fmtWatts(g.limitW).c_str(), g.useEnergy ? "energy counter" : "power sampling");
    if (o.twoZone())
        std::printf("Tariff: day %g UAH/kWh, night %g UAH/kWh (%02d:00-%02d:00)\n", o.tariff, o.nightTariff,
                    o.nightStart, o.nightEnd);
    else
        std::printf("Tariff: %g UAH/kWh\n", o.tariff);
    if (o.durationSec > 0.0)
        std::printf("Sampling every %d ms for %g s (Ctrl+C stops early)\n", o.intervalMs, o.durationSec);
    else
        std::printf("Sampling every %d ms, press Ctrl+C to stop\n", o.intervalMs);
    if (!o.logPath.empty()) std::printf("Logging to %s\n", o.logPath.c_str());
    std::printf("\n");
}

void printSummary(const Options& o, const std::vector<Gpu>& gpus, double elapsed) {
    std::printf("\nSession %s (%.1f s)\n", fmtHms(elapsed).c_str(), elapsed);
    double zoneJ[2] = {0.0, 0.0};
    for (const Gpu& g : gpus) {
        std::printf("  GPU %d %s: %s, average %s, peak %s, cost %s\n", g.index, g.name.c_str(),
                    fmtEnergy(g.totalJ()).c_str(), fmtWatts(elapsed > 0.0 ? g.totalJ() / elapsed : NAN).c_str(),
                    fmtWatts(g.peakW).c_str(), fmtUah(costOf(o, g.energyJ)).c_str());
        if (g.errors > 0)
            std::printf("    warning: %u NVML read%s failed, last error: %s\n", g.errors, g.errors == 1 ? "" : "s",
                        nvmlErrorString(g.lastError));
        zoneJ[0] += g.energyJ[0];
        zoneJ[1] += g.energyJ[1];
    }
    if (o.twoZone()) {
        std::printf("  Day zone:   %s x %g UAH/kWh = %s\n", fmtEnergy(zoneJ[0]).c_str(), o.tariff,
                    fmtUah(zoneJ[0] * o.tariff / kJoulesPerKwh).c_str());
        std::printf("  Night zone: %s x %g UAH/kWh = %s\n", fmtEnergy(zoneJ[1]).c_str(), o.nightTariff,
                    fmtUah(zoneJ[1] * o.nightTariff / kJoulesPerKwh).c_str());
    }
    const double totalJ = zoneJ[0] + zoneJ[1];
    std::printf("Energy: %.6f kWh\n", totalJ / kJoulesPerKwh);
    std::printf("Accumulated cost: %s\n", fmtUah(costOf(o, zoneJ)).c_str());
    if (elapsed > 0.0) {
        const double avgKw = totalJ / elapsed / 1000.0;
        const double nightHours = o.twoZone() ? (o.nightEnd - o.nightStart + 24) % 24 : 0;
        const double perDay =
            avgKw * ((24.0 - nightHours) * o.tariff + nightHours * std::max(o.nightTariff, 0.0));
        std::printf("At the average %s around the clock: %.2f UAH/hour, %.2f UAH/day, %.2f UAH/month (30 days)\n",
                    fmtWatts(avgKw * 1000.0).c_str(), perDay / 24.0, perDay, perDay * 30.0);
    }
}

void writeLog(std::FILE* f, const Options& o, const std::vector<Gpu>& gpus, WallClock::time_point wall,
              double elapsed, int zone) {
    const std::string timestamp = localTimestamp(wall);
    for (const Gpu& g : gpus) {
        const std::string power = std::isnan(g.powerW) ? "" : strf("%.3f", g.powerW);
        std::fprintf(f, "%s,%.3f,%d,%s,%.6f,%.6f,%g\n", timestamp.c_str(), elapsed, g.index, power.c_str(),
                     g.totalJ() / 3600.0, costOf(o, g.energyJ), tariffOf(o, zone));
    }
    std::fflush(f);
}

// ---------------------------------------------------------------------------------------------
// GPUs

bool openGpus(const Options& o, std::vector<Gpu>& gpus) {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) {
        std::fprintf(stderr, "error: CUDA runtime: %s\n", cudaGetErrorString(status));
        return false;
    }
    if (count == 0) {
        std::fprintf(stderr, "error: no CUDA devices found\n");
        return false;
    }
    std::vector<int> indices = o.devices;
    if (indices.empty())
        for (int d = 0; d < count; ++d) indices.push_back(d);

    for (int d : indices) {
        if (d >= count) {
            std::fprintf(stderr, "error: CUDA device %d does not exist (%d device%s found)\n", d, count,
                         count == 1 ? "" : "s");
            return false;
        }
        cudaDeviceProp prop{};
        char busId[32] = {};
        cudaError_t e = cudaGetDeviceProperties(&prop, d);
        if (e == cudaSuccess) e = cudaDeviceGetPCIBusId(busId, sizeof busId, d);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "error: CUDA device %d: %s\n", d, cudaGetErrorString(e));
            return false;
        }

        Gpu g;
        g.index = d;
        g.name = prop.name;
        g.info = strf("sm_%d%d, %.1f GiB, PCI %s", prop.major, prop.minor,
                      static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0), busId);
        const nvmlReturn_t found = nvmlDeviceGetHandleByPciBusId(busId, &g.nvml);
        if (found != NVML_SUCCESS) {
            std::fprintf(stderr, "error: GPU %d (%s) is not accessible through NVML: %s\n", d, g.name.c_str(),
                         nvmlErrorString(found));
            return false;
        }

        unsigned int mw = 0;
        unsigned long long mj = 0;
        const nvmlReturn_t powerStatus = nvmlDeviceGetPowerUsage(g.nvml, &mw);
        const nvmlReturn_t energyStatus = nvmlDeviceGetTotalEnergyConsumption(g.nvml, &mj);
        g.hasPower = powerStatus == NVML_SUCCESS;
        switch (o.method) {
        case Method::Auto: g.useEnergy = energyStatus == NVML_SUCCESS; break;
        case Method::Energy: g.useEnergy = true; break;
        case Method::Power: g.useEnergy = false; break;
        }
        const nvmlReturn_t needed = g.useEnergy ? energyStatus : powerStatus;
        if (needed != NVML_SUCCESS) {
            std::fprintf(stderr, "error: GPU %d (%s) does not report %s: %s\n", d, g.name.c_str(),
                         g.useEnergy ? "energy consumption" : "power usage", nvmlErrorString(needed));
            return false;
        }

        unsigned int limitMw = 0;
        if (nvmlDeviceGetEnforcedPowerLimit(g.nvml, &limitMw) == NVML_SUCCESS) g.limitW = limitMw / 1000.0;
        gpus.push_back(g);
    }
    return true;
}

void recordError(Gpu& g, nvmlReturn_t r) {
    ++g.errors;
    g.lastError = r;
}

// Reads the GPU and adds the energy used since its previous reading to `zone`. The first
// successful reading only sets the baseline.
void sample(Gpu& g, Clock::time_point now, int zone) {
    double powerW = NAN;
    if (g.hasPower) {
        unsigned int mw = 0;
        const nvmlReturn_t r = nvmlDeviceGetPowerUsage(g.nvml, &mw);
        if (r == NVML_SUCCESS) powerW = mw / 1000.0;
        else recordError(g, r);
    }
    const double dt = std::chrono::duration<double>(now - g.lastT).count();
    if (g.useEnergy) {
        unsigned long long mj = 0;
        const nvmlReturn_t r = nvmlDeviceGetTotalEnergyConsumption(g.nvml, &mj);
        if (r == NVML_SUCCESS) {
            // The counter restarts from zero when the driver reloads; that interval is dropped.
            if (g.haveMj && mj >= g.lastMj) {
                const double joules = static_cast<double>(mj - g.lastMj) / 1000.0;
                g.energyJ[zone] += joules;
                if (!g.hasPower && dt > 0.0) powerW = joules / dt;
            }
            g.lastMj = mj;
            g.haveMj = true;
            g.lastT = now;
        } else {
            recordError(g, r);
        }
    } else if (!std::isnan(powerW)) {
        // Trapezoidal rule between consecutive power readings.
        if (!std::isnan(g.integW)) g.energyJ[zone] += 0.5 * (g.integW + powerW) * dt;
        g.integW = powerW;
        g.lastT = now;
    }
    g.powerW = powerW;
    g.peakW = std::fmax(g.peakW, powerW);
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    switch (parseArgs(argc, argv, opt)) {
    case Parse::Exit: return 0;
    case Parse::Error: return 2;
    case Parse::Run: break;
    }

    const nvmlReturn_t nvmlStatus = nvmlInit();
    if (nvmlStatus != NVML_SUCCESS) {
        std::fprintf(stderr, "error: cannot initialize NVML: %s\n", nvmlErrorString(nvmlStatus));
        return 1;
    }
    struct NvmlSession {
        ~NvmlSession() { nvmlShutdown(); }
    } nvmlSession;

    std::vector<Gpu> gpus;
    if (!openGpus(opt, gpus)) return 1;

    std::FILE* log = nullptr;
    if (!opt.logPath.empty()) {
        log = std::fopen(opt.logPath.c_str(), "a");
        if (!log) {
            std::fprintf(stderr, "error: cannot open log file '%s': %s\n", opt.logPath.c_str(), std::strerror(errno));
            return 1;
        }
        std::fseek(log, 0, SEEK_END);
        if (std::ftell(log) == 0)
            std::fputs("timestamp,elapsed_s,gpu,power_w,energy_wh,cost_uah,tariff_uah_per_kwh\n", log);
    }

    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);
#ifdef SIGBREAK
    std::signal(SIGBREAK, onSignal);
#endif

    Terminal term;
    const bool live = !opt.quiet && term.live();
    if (!opt.quiet) {
        printHeader(opt, gpus);
        if (!live) std::printf("%-9s%s\n", "Elapsed", tableHeader().c_str());
    }

    const auto interval = std::chrono::milliseconds(opt.intervalMs);
    const bool timed = opt.durationSec > 0.0;
    const Clock::time_point t0 = Clock::now();
    const Clock::time_point deadline =
        t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(opt.durationSec));
    Clock::time_point now = t0;
    Clock::time_point next = t0 + interval;
    double elapsed = 0.0;
    for (;;) {
        const WallClock::time_point wall = WallClock::now();
        const int zone = zoneAt(opt, WallClock::to_time_t(wall));
        for (Gpu& g : gpus) sample(g, now, zone);
        elapsed = std::chrono::duration<double>(now - t0).count();

        if (log) writeLog(log, opt, gpus, wall, elapsed, zone);
        if (live) {
            std::vector<std::string> lines = tableRows(opt, gpus, elapsed);
            lines.insert(lines.begin(), tableHeader());
            lines.push_back(statusLine(opt, gpus, elapsed, zone));
            term.redraw(lines);
        } else if (!opt.quiet) {
            const std::string prefix = fmtHms(elapsed);
            for (const std::string& row : tableRows(opt, gpus, elapsed))
                std::printf("%-9s%s\n", prefix.c_str(), row.c_str());
            std::fflush(stdout);
        }

        if (g_stop || (timed && now >= deadline)) break;
        const Clock::time_point target = timed ? std::min(next, deadline) : next;
        while (!g_stop && Clock::now() < target)
            std::this_thread::sleep_for(std::min<Clock::duration>(target - Clock::now(), std::chrono::milliseconds(50)));
        now = Clock::now();
        next += interval;
        if (next <= now) next = now + interval;  // fell behind, e.g. the process was suspended
    }

    if (log) std::fclose(log);
    printSummary(opt, gpus, elapsed);
    return 0;
}
