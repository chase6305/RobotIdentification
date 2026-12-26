#include <cfenv>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "robot_identification/identification.h"

#if defined(__unix__)
#include <sys/resource.h>

#include <csignal>
#endif

namespace {

struct Fixture {
    const std::string path = "robot_identification_csv_fixture.csv";
    ~Fixture() { std::remove(path.c_str()); }
    void Write(const std::string& text) const {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output << text;
        output.close();
        if (!output) throw std::runtime_error("could not create CSV fixture");
    }
};

std::string Header(bool raw) {
    return raw ? "time_s,q/joint,tau/joint" : "time_s,q/joint,dq/joint,ddq/joint,tau/joint";
}

std::string Row(bool raw, const std::string& time, const std::string& position) {
    return time + "," + position + (raw ? ",3" : ",1,2,3");
}

void Read(bool raw, const std::string& path) {
    if (raw) {
        (void)robot_identification::ReadRawDatasetCsv(path);
    } else {
        (void)robot_identification::ReadDatasetCsv(path);
    }
}

void ExpectRejected(bool raw, const Fixture& fixture, const std::string& text) {
    fixture.Write(text);
    bool rejected = false;
    try {
        Read(raw, fixture.path);
    } catch (const std::exception&) {
        rejected = true;
    }
    if (!rejected) throw std::runtime_error("invalid CSV was accepted");
}

void TestNumericGrammar() {
    const Fixture fixture;
    for (bool raw : {false, true}) {
        for (int rows = 0; rows < 3; ++rows) {
            std::string text = Header(raw) + "\n\n";
            for (int row = 0; row < rows; ++row) text += Row(raw, std::to_string(row), "1") + "\n";
            if (raw || rows == 0) {
                ExpectRejected(raw, fixture, text);
            } else {
                fixture.Write(text);
                const auto data = robot_identification::ReadDatasetCsv(fixture.path);
                if (data.samples.size() != static_cast<std::size_t>(rows) || !data.Validate())
                    throw std::runtime_error("short processed CSV changed its valid row contract");
            }
        }
        for (const std::string token : {"0",
                                        "-0",
                                        "9",
                                        "-9",
                                        " +7",
                                        "0x9",
                                        "-0X9",
                                        "10",
                                        "99",
                                        "-99",
                                        " +10",
                                        "00",
                                        "09",
                                        "0x10",
                                        "0x99",
                                        "-0X99",
                                        "0x99p+2",
                                        " +1.25",
                                        "\t-2.5e+2",
                                        "\r\f\v1.25",
                                        "0x1.8p+2",
                                        "-0x.8",
                                        " +0X1.8P+2",
                                        "0x1e2",
                                        "1.",
                                        ".5",
                                        "0e-9999",
                                        "-0x0p-9999",
                                        "0x1p+2",
                                        "-0X1P-2",
                                        "1.7976931348623157e308",
                                        "2.2250738585072014e-308"}) {
            const double expected = std::stod(token);
            for (const std::string newline : {"\n", "\r\n"}) {
                // Blank rows and a final row without a newline remain valid.
                fixture.Write(Header(raw) + newline + Row(raw, "0", token) + newline + newline + Row(raw, "1", token) +
                              newline + Row(raw, "2", token));
                double value = 0;
                if (raw) {
                    const auto dataset = robot_identification::ReadRawDatasetCsv(fixture.path);
                    if (dataset.time_seconds.size() != 3) throw std::runtime_error("raw CSV lost rows");
                    value = dataset.position(2, 0);
                } else {
                    const auto dataset = robot_identification::ReadDatasetCsv(fixture.path);
                    if (dataset.samples.size() != 3) throw std::runtime_error("processed CSV lost rows");
                    value = dataset.samples.back().position[0];
                }
                if (value != expected || std::signbit(value) != std::signbit(expected)) {
                    throw std::runtime_error("CSV changed a supported numeric value");
                }
            }
        }
        for (const std::string& token :
             std::vector<std::string>{"",        " ",          "1 ",        "1junk",
                                      "99junk",  "10 ",        "10x",       "00p0",
                                      "09e",     "0x99junk",   "1e",        "1e+",
                                      "1e-",     "1\t",        "+",         "-",
                                      " \t-",    "nan",        "inf",       "-infinity",
                                      "1e9999",  "1e-9999",    "\"1\"",     "1,2",
                                      "--1",     "+-1",        "-+1",       "++1",
                                      "0x-1",    "0x+1",       "-0x-1",     "0x",
                                      "0x1p",    "0x1e+2",     "0x1p+1024", "0x1p-1075",
                                      "0x1p+-2", "-0X0P+-999", "0x1p--2",   "0x1p-+2",
                                      "0x1p++2", "1_000",      "１２",      std::string("1\0junk", 6)}) {
            ExpectRejected(raw, fixture,
                           Header(raw) + "\n" + Row(raw, "0", token) + "\n" + Row(raw, "1", "2") + "\n" +
                               Row(raw, "2", "3") + "\n");
        }
        const std::string valid_prefix = Header(raw) + "\n" + Row(raw, "0", "1") + "\n" + Row(raw, "1", "2") + "\n";
        for (const std::string& malformed :
             std::vector<std::string>{Row(raw, "2", "3") + ",", Row(raw, "2", "3") + ",4", "2,3",
                                      Row(raw, "2", "3") + std::string(1, '\0')}) {
            ExpectRejected(raw, fixture, valid_prefix + malformed);
        }
        ExpectRejected(raw, fixture, valid_prefix + Row(raw, "1", "3"));
        ExpectRejected(raw, fixture, Header(raw) + "\n\r\n");
        ExpectRejected(raw, fixture, "time_s,q/a,tau/b\n0,1,2\n1,2,3\n2,3,4\n");
    }
}

void TestTimestampDiagnostics() {
    const Fixture fixture;
    for (bool raw : {false, true}) {
        for (const std::string timestamp : {"0", "-1"}) {
            // The invalid timestamp must be diagnosed before a later malformed
            // numeric row, and blank lines must count toward the physical line.
            fixture.Write(Header(raw) + "\n" + Row(raw, "0", "1") + "\n\n" + Row(raw, timestamp, "2") + "\n" +
                          Row(raw, "2", "bad"));
            bool rejected = false;
            try {
                Read(raw, fixture.path);
            } catch (const std::runtime_error& error) {
                rejected = std::string(error.what()).find("timestamp must be strictly increasing at line 4") !=
                           std::string::npos;
            }
            if (!rejected) throw std::runtime_error("CSV did not locate the first invalid timestamp");
        }
        fixture.Write(Header(raw) + "\r\n" + Row(raw, "-3", "1") + "\r\n\r\n" + Row(raw, "-2", "2") + "\r\n" +
                      Row(raw, "-1", "3"));
        Read(raw, fixture.path);
    }
}

void TestInvalidFieldsAcrossSignals() {
    const Fixture fixture;
    for (bool raw : {false, true}) {
        const std::string prefix = Header(raw) + "\n" + Row(raw, "0", "1") + "\n" + Row(raw, "1", "2") + "\n";
        const std::size_t columns = raw ? 3 : 5;
        for (std::size_t column = 0; column < columns; ++column) {
            for (const std::string token : {"nan", "1e9999", "1e-9999"}) {
                std::string row;
                for (std::size_t field = 0; field < columns; ++field) {
                    if (field) row += ',';
                    row += field == column ? token : "2";
                }
                ExpectRejected(raw, fixture, prefix + row);
            }
        }
    }
}

void TestHeaderNamesBeforeRows() {
    const Fixture fixture;
    for (bool raw : {false, true}) {
        for (const auto& names :
             {std::vector<std::string>{"same", "same"}, std::vector<std::string>{"a\rb", "other"}}) {
            std::string header = "time_s";
            for (const auto& prefix :
                 raw ? std::vector<std::string>{"q/", "tau/"} : std::vector<std::string>{"q/", "dq/", "ddq/", "tau/"}) {
                for (const auto& name : names) header += "," + prefix + name;
            }
            fixture.Write(header + "\ninvalid-data-must-not-be-read\n");
            bool rejected = false;
            try {
                Read(raw, fixture.path);
            } catch (const std::runtime_error& error) {
                const std::string message = error.what();
                // A CR inside a name may end a malformed CR-style header.
                // Both diagnoses must reject it before parsing the bad row.
                rejected =
                    message.find("CSV joint names") != std::string::npos || message.find("header") != std::string::npos;
            }
            if (!rejected) throw std::runtime_error("invalid CSV header names reached row parsing");
        }
    }
}

void TestLongHeaders() {
    const Fixture fixture;
    for (bool raw : {false, true}) {
        for (const auto length : {2042, 4088, 8180}) {
            std::string name = "关节";
            name.append(length - name.size(), 'x');
            std::string header = "time_s,q/" + name;
            if (!raw) header += ",dq/" + name + ",ddq/" + name;
            header += ",tau/" + name;
            ExpectRejected(raw, fixture, header);
            for (const std::string newline : {"\n", "\r\n", "\r"}) {
                // Cross file-buffer boundaries, including CR/LF lookahead,
                // blank records and an unterminated final numeric record.
                fixture.Write(header + newline + newline + Row(raw, "0", "1") + newline + Row(raw, "1", "2") + newline +
                              Row(raw, "2", "3"));
                if (raw) {
                    const auto data = robot_identification::ReadRawDatasetCsv(fixture.path);
                    if (data.joint_names != std::vector<std::string>{name} || data.time_seconds.size() != 3)
                        throw std::runtime_error("long raw CSV header changed a name or record boundary");
                } else {
                    const auto data = robot_identification::ReadDatasetCsv(fixture.path);
                    if (data.joint_names != std::vector<std::string>{name} || data.samples.size() != 3)
                        throw std::runtime_error("long processed CSV header changed a name or record boundary");
                }
            }
        }
    }
}

void RequireSameValue(double actual, double expected) {
    if (actual != expected || std::signbit(actual) != std::signbit(expected)) {
        throw std::runtime_error("CSV did not preserve a finite value exactly");
    }
}

void TestSmallIntegers() {
    const Fixture fixture;
    for (const bool raw : {false, true}) {
        for (int value = 0; value < 100; ++value) {
            const std::string digits = (value < 10 ? "0" : "") + std::to_string(value);
            for (const std::string sign : {"", "+", "-", " \t+"}) {
                const std::string token = sign + digits;
                std::string signals;
                for (int group = 0; group < (raw ? 2 : 4); ++group) signals += "," + token;
                fixture.Write(Header(raw) + "\n0" + signals + "\n11" + signals + "\n99" + signals);
                const double expected = std::stod(token);
                if (raw) {
                    const auto data = robot_identification::ReadRawDatasetCsv(fixture.path);
                    RequireSameValue(data.time_seconds[2], 99.);
                    RequireSameValue(data.position(2, 0), expected);
                    RequireSameValue(data.torque(2, 0), expected);
                } else {
                    const auto data = robot_identification::ReadDatasetCsv(fixture.path);
                    const auto& sample = data.samples[2];
                    RequireSameValue(sample.time_seconds, 99.);
                    for (const auto* signal :
                         {&sample.position, &sample.velocity, &sample.acceleration, &sample.torque})
                        RequireSameValue((*signal)[0], expected);
                }
            }
        }
    }
}

void CheckRoundTrip(const Fixture& fixture, const std::vector<double>& values) {
    robot_identification::RawDataset raw;
    raw.joint_names = {"joint"};
    raw.time_seconds.resize(values.size());
    raw.position.resize(values.size(), 1);
    raw.torque.resize(values.size(), 1);
    robot_identification::Dataset processed;
    processed.joint_names = raw.joint_names;
    for (std::size_t index = 0; index < values.size(); ++index) {
        raw.time_seconds[index] = index * 0.125;
        raw.position(index, 0) = values[index];
        raw.torque(index, 0) = -values[index];
        processed.samples.push_back({raw.time_seconds[index], Eigen::VectorXd::Constant(1, values[index]),
                                     Eigen::VectorXd::Constant(1, -values[index]),
                                     Eigen::VectorXd::Constant(1, values[index]),
                                     Eigen::VectorXd::Constant(1, -values[index])});
    }
    robot_identification::WriteRawDatasetCsv(raw, fixture.path);
    const auto restored_raw = robot_identification::ReadRawDatasetCsv(fixture.path);
    if (restored_raw.joint_names != raw.joint_names || restored_raw.time_seconds.size() != raw.time_seconds.size() ||
        !restored_raw.Validate()) {
        throw std::runtime_error("raw round trip changed dimensions");
    }
    for (std::size_t index = 0; index < values.size(); ++index) {
        RequireSameValue(restored_raw.time_seconds[index], raw.time_seconds[index]);
        RequireSameValue(restored_raw.position(index, 0), values[index]);
        RequireSameValue(restored_raw.torque(index, 0), -values[index]);
    }
    robot_identification::WriteDatasetCsv(processed, fixture.path);
    const auto restored = robot_identification::ReadDatasetCsv(fixture.path);
    if (restored.joint_names != processed.joint_names || restored.samples.size() != values.size() ||
        !restored.Validate()) {
        throw std::runtime_error("processed round trip changed dimensions");
    }
    for (std::size_t index = 0; index < values.size(); ++index) {
        const auto& sample = restored.samples[index];
        RequireSameValue(sample.time_seconds, raw.time_seconds[index]);
        RequireSameValue(sample.position[0], values[index]);
        RequireSameValue(sample.velocity[0], -values[index]);
        RequireSameValue(sample.acceleration[0], values[index]);
        RequireSameValue(sample.torque[0], -values[index]);
    }
}

std::vector<double> FiniteValues() {
    std::vector<double> values{0.0,
                               -0.0,
                               std::numeric_limits<double>::denorm_min(),
                               std::nextafter(std::numeric_limits<double>::min(), 0.0),
                               std::numeric_limits<double>::min(),
                               std::numeric_limits<double>::max(),
                               1e-310};
    // Fixed bit patterns cover every finite exponent without an RNG library.
    static_assert(sizeof(double) == sizeof(std::uint64_t));
    static_assert(std::numeric_limits<double>::is_iec559);
    std::uint64_t bits = 0x9e3779b97f4a7c15ULL;
    for (int index = 0; index < 4096; ++index) {
        bits ^= bits << 13;
        bits ^= bits >> 7;
        bits ^= bits << 17;
        const std::uint64_t pattern = (bits & 0x800fffffffffffffULL) | (std::uint64_t(index % 2047) << 52);
        double value = 0;
        std::memcpy(&value, &pattern, sizeof(value));
        if (!std::isfinite(value)) throw std::runtime_error("finite bit-pattern fixture is invalid");
        values.push_back(value);
        // Coarse significands complement full-width random fractions.
        const std::uint64_t coarse = pattern & 0xffffffff00000000ULL;
        std::memcpy(&value, &coarse, sizeof(value));
        values.push_back(value);
    }
    // Decimal notation changes and exactly represented integer boundaries
    // complement the random significands at every binary exponent.
    const auto append_neighbors = [&](double value) {
        for (const double neighbor :
             {std::nextafter(value, 0.), value, std::nextafter(value, std::numeric_limits<double>::infinity())}) {
            values.push_back(neighbor);
            values.push_back(-neighbor);
        }
    };
    // Exact quarter steps and their adjacent representable fractions.
    for (int index = 1; index <= 257; ++index) append_neighbors(index * .25);
    for (const double value :
         {8191.75, 8192., 65535.75, 65536., 999999999999999.75, 1e15, std::ldexp(1., 49), std::ldexp(1., 50)})
        append_neighbors(value);
    const double coarse_step = std::ldexp(1., 29);
    const double coarse_boundary = std::floor(1e15 / coarse_step) * coarse_step;
    append_neighbors(coarse_boundary);
    append_neighbors(coarse_boundary + coarse_step);
    for (int exponent = -323; exponent <= 308; ++exponent) append_neighbors(std::pow(10., exponent));
    for (const int exponent : {0, 20, 52, 53, 63, 64, 1023}) append_neighbors(std::ldexp(1., exponent));
    return values;
}

void TestFiniteRangeRoundTrip() {
    const Fixture fixture;
    CheckRoundTrip(fixture, FiniteValues());
    for (bool raw : {false, true}) {
        for (const std::string token : {"4.9406564584124654e-324", "0x1p-1074", "+0X1P-1074", "-0x1p-1074"}) {
            fixture.Write(Header(raw) + "\n" + Row(raw, "0", token) + "\n" + Row(raw, "1", token) + "\n" +
                          Row(raw, "2", token));
            const double expected = (token.front() == '-' ? -1.0 : 1.0) * std::numeric_limits<double>::denorm_min();
            const double actual = raw ? robot_identification::ReadRawDatasetCsv(fixture.path).position(0, 0)
                                      : robot_identification::ReadDatasetCsv(fixture.path).samples[0].position[0];
            RequireSameValue(actual, expected);
        }
    }
}

void TestWriterFormattingAndRounding() {
    struct RestoreRounding {
        int previous = std::fegetround();
        ~RestoreRounding() {
            if (previous != -1) std::fesetround(previous);
        }
    } restore_rounding;
    const Fixture fixture;
    auto values = FiniteValues();
    // Dense zeros exercise repeated buffer flushes without losing their signs.
    for (int index = 0; index < 8193; ++index) values.push_back(index % 2 ? -0. : 0.);
    robot_identification::RawDataset raw;
    robot_identification::Dataset processed;
    raw.joint_names = processed.joint_names = {"joint"};
    raw.time_seconds.resize(static_cast<Eigen::Index>(values.size()));
    raw.position.resize(raw.time_seconds.size(), 1);
    raw.torque.resize(raw.time_seconds.size(), 1);
    for (Eigen::Index row = 0; row < raw.time_seconds.size(); ++row) {
        const double value = values[static_cast<std::size_t>(row)];
        raw.time_seconds[row] = static_cast<double>(row) * .5;
        raw.position(row, 0) = value;
        raw.torque(row, 0) = -value;
        processed.samples.push_back({raw.time_seconds[row], Eigen::VectorXd::Constant(1, value),
                                     Eigen::VectorXd::Constant(1, -value), Eigen::VectorXd::Constant(1, value),
                                     Eigen::VectorXd::Constant(1, -value)});
    }
    raw.time_seconds[0] = processed.samples[0].time_seconds = -0.;
    for (const int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        if (std::fesetround(mode) != 0) continue;
        for (const bool is_raw : {true, false}) {
            // Independent stream formatting specifies the existing byte contract,
            // including signed zero and the caller's current rounding direction.
            std::ostringstream expected;
            expected.imbue(std::locale::classic());
            expected << Header(is_raw) << '\n' << std::setprecision(17);
            for (Eigen::Index row = 0; row < raw.time_seconds.size(); ++row) {
                const double value = raw.position(row, 0);
                expected << raw.time_seconds[row] << ',' << value;
                if (!is_raw) expected << ',' << -value << ',' << value;
                expected << ',' << -value << '\n';
            }
            if (is_raw)
                robot_identification::WriteRawDatasetCsv(raw, fixture.path);
            else
                robot_identification::WriteDatasetCsv(processed, fixture.path);
            std::ifstream input(fixture.path, std::ios::binary);
            const std::string actual{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
            if (actual != expected.str())
                throw std::runtime_error("CSV writer changed numeric formatting or directed rounding");
            if (std::fegetround() != mode) throw std::runtime_error("CSV writer changed the caller's rounding mode");
        }
    }
}

class CommaPunctuation : public std::numpunct<char> {
protected:
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return '.'; }
    std::string do_grouping() const override { return "\3"; }
};

class RestoreLocales {
public:
    RestoreLocales() : cpp_locale_(std::locale()), numeric_locale_(std::setlocale(LC_NUMERIC, nullptr)) {}
    ~RestoreLocales() {
        std::locale::global(cpp_locale_);
        std::setlocale(LC_NUMERIC, numeric_locale_.c_str());
    }

private:
    std::locale cpp_locale_;
    std::string numeric_locale_;
};

void TestLocaleIndependence() {
    const RestoreLocales restore;
    // The custom C++ locale always exercises decimal and grouping changes.
    std::locale::global(std::locale(std::locale::classic(), new CommaPunctuation));
    // Also exercise the independent C numeric locale when installed on the host.
    for (const char* name : {"en_DK.utf8", "de_DE.UTF-8", "fr_FR.UTF-8"}) {
        if (std::setlocale(LC_NUMERIC, name) && std::string(std::localeconv()->decimal_point) == ",") break;
    }
    const Fixture fixture;
    for (bool raw : {false, true}) {
        fixture.Write(Header(raw) + "\n" + Row(raw, "0", "1.25") + "\n" + Row(raw, "1", "2.5") + "\n" +
                      Row(raw, "2", "3.75"));
        const double actual = raw ? robot_identification::ReadRawDatasetCsv(fixture.path).position(0, 0)
                                  : robot_identification::ReadDatasetCsv(fixture.path).samples[0].position[0];
        RequireSameValue(actual, 1.25);
    }
    CheckRoundTrip(fixture, {1234.125, -1234567.75, 1e-310});
    std::ifstream input(fixture.path);
    std::string header;
    std::string row;
    std::getline(input, header);
    std::getline(input, row);
    if (row != "0,1234.125,-1234.125,1234.125,-1234.125") {
        throw std::runtime_error("numeric locale changed the CSV output bytes");
    }
}

void TestRangeErrorLocation() {
    const Fixture fixture;
    for (bool raw : {false, true}) {
        fixture.Write(Header(raw) + "\n\n" + Row(raw, "0", "1e-9999") + "\n" + Row(raw, "1", "2") + "\n" +
                      Row(raw, "2", "3"));
        bool located = false;
        try {
            Read(raw, fixture.path);
        } catch (const std::out_of_range& error) {
            located = std::string(error.what()).find("line 3, column 2") != std::string::npos;
        }
        if (!located) throw std::runtime_error("CSV range error lost its source location");
    }
}

void TestMultipleJoints() {
    const Fixture fixture;
    for (int dof : {1, 2, 9}) {
        robot_identification::RawDataset raw;
        robot_identification::Dataset processed;
        for (int joint = 0; joint < dof; ++joint) raw.joint_names.push_back("关节" + std::to_string(joint));
        processed.joint_names = raw.joint_names;
        constexpr int count = 257;
        raw.time_seconds.resize(count);
        raw.position.resize(count, dof);
        raw.torque.resize(count, dof);
        for (int row = 0; row < count; ++row) {
            raw.time_seconds[row] = row * 0.03125;
            for (int joint = 0; joint < dof; ++joint) {
                raw.position(row, joint) = std::sin(row * 0.13 + joint);
                raw.torque(row, joint) = row * dof + joint;
            }
            processed.samples.push_back({raw.time_seconds[row], raw.position.row(row).transpose(),
                                         Eigen::VectorXd::Constant(dof, row * 0.125),
                                         Eigen::VectorXd::Constant(dof, -row * 0.25), raw.torque.row(row).transpose()});
        }
        robot_identification::WriteRawDatasetCsv(raw, fixture.path);
        const auto restored = robot_identification::ReadRawDatasetCsv(fixture.path);
        if (restored.joint_names != raw.joint_names || !restored.time_seconds.isApprox(raw.time_seconds, 0) ||
            !restored.position.isApprox(raw.position, 0) || !restored.torque.isApprox(raw.torque, 0)) {
            throw std::runtime_error("raw CSV changed joint order or matrix layout");
        }
        robot_identification::WriteDatasetCsv(processed, fixture.path);
        const auto restored_processed = robot_identification::ReadDatasetCsv(fixture.path);
        if (restored_processed.joint_names != raw.joint_names || restored_processed.samples.size() != count) {
            throw std::runtime_error("processed CSV changed joint order or sample count");
        }
        for (int row = 0; row < count; ++row) {
            const auto& actual = restored_processed.samples[row];
            const auto& expected = processed.samples[row];
            if (actual.time_seconds != expected.time_seconds || !actual.position.isApprox(expected.position, 0) ||
                !actual.velocity.isApprox(expected.velocity, 0) ||
                !actual.acceleration.isApprox(expected.acceleration, 0) ||
                !actual.torque.isApprox(expected.torque, 0)) {
                throw std::runtime_error("processed CSV changed signal group layout");
            }
        }
    }
}

#if defined(__unix__)
class RejectFileWrites {
public:
    explicit RejectFileWrites(rlim_t maximum_bytes) {
        if (getrlimit(RLIMIT_FSIZE, &previous_) != 0) throw std::runtime_error("cannot read file size limit");
        previous_handler_ = std::signal(SIGXFSZ, SIG_IGN);
        if (previous_handler_ == SIG_ERR) throw std::runtime_error("cannot ignore file size signal");
        auto limited = previous_;
        limited.rlim_cur = maximum_bytes;
        if (setrlimit(RLIMIT_FSIZE, &limited) != 0) {
            std::signal(SIGXFSZ, previous_handler_);
            throw std::runtime_error("cannot set file size limit");
        }
    }
    ~RejectFileWrites() {
        if (setrlimit(RLIMIT_FSIZE, &previous_) != 0) std::terminate();
        std::signal(SIGXFSZ, previous_handler_);
    }

private:
    struct rlimit previous_ {};
    void (*previous_handler_)(int) = SIG_DFL;
};

void TestFinalWriteFailure() {
    const Fixture fixture;
    for (bool raw : {false, true}) {
        for (int row_count : {3, 4099}) {
            std::string expected = Header(raw) + "\n";
            for (int row = 0; row < row_count; ++row)
                expected += Row(raw, std::to_string(row), "1.2345678901234567") + "\n";
            fixture.Write(expected);
            const auto raw_data =
                raw ? robot_identification::ReadRawDatasetCsv(fixture.path) : robot_identification::RawDataset{};
            const auto processed =
                raw ? robot_identification::Dataset{} : robot_identification::ReadDatasetCsv(fixture.path);
            // Small files can fail only at close; larger files also cross the
            // filebuf and numeric-output buffer boundaries before failing.
            const std::vector<rlim_t> limits = row_count == 3
                                                   ? std::vector<rlim_t>{0, static_cast<rlim_t>(expected.size() - 1)}
                                                   : std::vector<rlim_t>{0, 8191, 8192, 16383, 16384, 16385, 32768};
            for (const rlim_t maximum_bytes : limits) {
                bool reported_write_failure = false;
                {
                    const RejectFileWrites limit(maximum_bytes);
                    try {
                        if (raw) {
                            robot_identification::WriteRawDatasetCsv(raw_data, fixture.path);
                        } else {
                            robot_identification::WriteDatasetCsv(processed, fixture.path);
                        }
                    } catch (const std::runtime_error& error) {
                        reported_write_failure =
                            std::string(error.what()) ==
                            (raw ? "failed while writing raw dataset: " : "failed while writing dataset: ") +
                                fixture.path;
                    }
                }
                if (!reported_write_failure)
                    throw std::runtime_error("buffered CSV write failure was silently ignored");
                std::ifstream input(fixture.path, std::ios::binary);
                const std::string actual{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
                if (actual.size() > maximum_bytes || expected.compare(0, actual.size(), actual) != 0)
                    throw std::runtime_error("failed CSV write did not retain a correctly ordered prefix");
            }
        }
    }
}
#endif

void TestGeneratedCsv() {
    using namespace robot_identification;
    Fixture fixture;
    const HarmonicTrajectory trajectory(Eigen::Vector2d(.1, .2), Eigen::Matrix2d::Identity(),
                                        Eigen::Matrix2d::Constant(-.5), .3);
    const std::vector<std::string> names{"joint2", "joint1"};
    const auto contents = [&] {
        std::ifstream input(fixture.path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    };
    for (std::size_t count : {2, 401, 4097}) {
        Dataset dataset{names, {}};
        for (std::size_t i = 0; i < count; ++i) {
            const double time = trajectory.period_seconds() * i / (count - 1);
            const auto motion = trajectory.Evaluate(time);
            dataset.samples.push_back(
                {time, motion.position, motion.velocity, motion.acceleration, Eigen::Vector2d::Zero()});
        }
        WriteDatasetCsv(dataset, fixture.path);
        const auto expected = contents();
        WriteGeneratedDatasetCsv(
            names, count, [&](std::size_t i, Sample& row) { row = dataset.samples.at(i); }, fixture.path);
        if (contents() != expected) throw std::runtime_error("streamed trajectory changed CSV output");
    }
    fixture.Write("untouched");
    const auto reject = [&](const std::vector<std::string>& joints, std::size_t count,
                            const std::function<void(std::size_t, Sample&)>& generate) {
        try {
            WriteGeneratedDatasetCsv(joints, count, generate, fixture.path);
        } catch (const std::invalid_argument&) {
            if (contents() == "untouched") return;
        }
        throw std::runtime_error("invalid generator metadata did not preserve the existing file");
    };
    const auto unexpected = [](std::size_t, Sample&) { throw std::runtime_error("unexpected callback"); };
    reject(names, 3, {});
    reject(names, 0, unexpected);
    reject({}, 3, unexpected);
    reject({"joint", "joint"}, 3, unexpected);
    reject({"", "two"}, 3, unexpected);
    reject({"bad,name", "two"}, 3, unexpected);

    for (int fault : {0, 1, 2}) {
        std::size_t calls = 0;
        const auto generate = [&](std::size_t i, Sample& row) {
            ++calls;
            row.time_seconds = static_cast<double>(i);
            row.position = row.velocity = row.acceleration = row.torque = Eigen::Vector2d::Zero();
            if (i == 4096) {
                if (fault == 0) row.time_seconds -= 1.;
                if (fault == 1) row.position.resize(1);
                if (fault == 2) row.torque[0] = std::numeric_limits<double>::quiet_NaN();
            }
        };
        try {
            WriteGeneratedDatasetCsv(names, 5000, generate, fixture.path);
        } catch (const std::invalid_argument& error) {
            if (calls == 4097 && std::string(error.what()).find("4096") != std::string::npos) continue;
        }
        throw std::runtime_error("generated CSV did not stop at the first invalid sample");
    }
}

void TestLargeRawStorageBoundaries() {
    const Fixture fixture;
    for (const auto dimensions : {std::make_pair(14, 10003), std::make_pair(257, 1029)}) {
        const auto [dof, rows] = dimensions;
        robot_identification::RawDataset original;
        for (int joint = 0; joint < dof; ++joint) original.joint_names.push_back("axis_" + std::to_string(joint));
        original.time_seconds.resize(rows);
        original.position.resize(rows, dof);
        original.torque.resize(rows, dof);
        for (int row = 0; row < rows; ++row) {
            original.time_seconds[row] = row * .015625;
            for (int joint = 0; joint < dof; ++joint) {
                original.position(row, joint) = row * .125 - joint * .25;
                original.torque(row, joint) = -row * .5 + joint * .0625;
            }
        }
        original.position(0, 0) = original.torque(0, 0) = -0.;
        robot_identification::WriteRawDatasetCsv(original, fixture.path);
        const auto actual = robot_identification::ReadRawDatasetCsv(fixture.path);
        const auto same_bits = [](const auto& left, const auto& right) {
            return left.rows() == right.rows() && left.cols() == right.cols() &&
                   std::memcmp(left.data(), right.data(), static_cast<std::size_t>(left.size()) * sizeof(double)) == 0;
        };
        if (actual.joint_names != original.joint_names || !same_bits(actual.time_seconds, original.time_seconds) ||
            !same_bits(actual.position, original.position) || !same_bits(actual.torque, original.torque)) {
            throw std::runtime_error("large raw CSV lost/reordered rows, columns, or signed zero");
        }
        {
            std::ofstream append(fixture.path, std::ios::app);
            append << "100000,nan";
            for (int column = 1; column < 2 * dof; ++column) append << ",0";
            append << '\n';
        }
        bool rejected = false;
        try {
            (void)robot_identification::ReadRawDatasetCsv(fixture.path);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        if (!rejected) throw std::runtime_error("late malformed row bypassed raw CSV validation");
    }
}

}  // namespace

int main() {
    TestGeneratedCsv();
    TestLargeRawStorageBoundaries();
    TestHeaderNamesBeforeRows();
    TestLongHeaders();
    TestTimestampDiagnostics();
    TestInvalidFieldsAcrossSignals();
    TestNumericGrammar();
    TestSmallIntegers();
    TestFiniteRangeRoundTrip();
    TestWriterFormattingAndRounding();
    TestLocaleIndependence();
    TestRangeErrorLocation();
    TestMultipleJoints();
#if defined(__unix__)
    TestFinalWriteFailure();
#endif
}
