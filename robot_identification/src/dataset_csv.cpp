#include <algorithm>
#include <array>
#include <cfenv>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <istream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "data_validation.h"
#include "name_validation.h"
#include "robot_identification/identification.h"

namespace robot_identification {
namespace {

bool ReadCsvHeader(std::istream& input, std::string& line, char& separator) {
    line.clear();
    separator = '\n';
    // The header only needs byte delimiters. Use the existing file buffer
    // without constructing an istream sentry for every joint-name byte.
    auto* buffer = input.rdbuf();
    using Traits = std::char_traits<char>;
    while (true) {
        const auto value = buffer->sbumpc();
        if (Traits::eq_int_type(value, Traits::eof())) {
            input.setstate(std::ios::eofbit | std::ios::failbit);
            return !line.empty();
        }
        const char character = Traits::to_char_type(value);
        if (character == '\n') return true;
        if (character == '\r') {
            if (Traits::eq_int_type(buffer->sgetc(), Traits::to_int_type('\n'))) {
                buffer->sbumpc();
            } else {
                separator = '\r';
            }
            return true;
        }
        line.push_back(character);
    }
}

std::vector<std::string_view> SplitCsvHeader(const std::string& line) {
    std::vector<std::string_view> fields;
    // Views borrow the header until CsvInput finishes validating it. Keep
    // an empty field after a final comma.
    if (line.empty()) return fields;
    for (std::size_t begin = 0;;) {
        const auto end = line.find(',', begin);
        fields.emplace_back(line.data() + begin, end == std::string::npos ? line.size() - begin : end - begin);
        if (end == std::string::npos) break;
        begin = end + 1;
    }
    return fields;
}

void ValidateCsvJointNames(const std::vector<std::string>& names) {
    for (const auto& name : names) {
        if (name.empty() || name.find_first_of(",\r\n") != std::string::npos) {
            throw std::runtime_error("CSV joint names must be non-empty and contain no commas or newlines");
        }
    }
    if (!detail::HasUniqueNonemptyNames(names)) {
        throw std::runtime_error("CSV joint names must be unique");
    }
}

std::ofstream OpenCsvOutput(const std::string& path,
                            const std::vector<std::string>& joint_names,
                            std::initializer_list<const char*> prefixes,
                            const char* kind) {
    if (path.empty()) throw std::invalid_argument(std::string(kind) + " output path must not be empty");
    for (const auto& name : joint_names)
        if (name.find_first_of(",\r\n") != std::string::npos)
            throw std::invalid_argument("joint names in CSV must not contain commas or newlines");
    std::ofstream output(path, std::ios::trunc);
    if (!output) throw std::runtime_error("cannot open " + std::string(kind) + " output: " + path);
    output.imbue(std::locale::classic());
    output << "time_s";
    for (const char* prefix : prefixes)
        for (const auto& name : joint_names) output << ',' << prefix << name;
    output << '\n' << std::setprecision(17);
    return output;
}

struct CsvOutputFailure {};

class CsvNumericOutput {
public:
    explicit CsvNumericOutput(std::ostream& output)
        : output_(output), nearest_rounding_(std::fegetround() == FE_TONEAREST) {}
    CsvNumericOutput(const CsvNumericOutput&) = delete;
    CsvNumericOutput& operator=(const CsvNumericOutput&) = delete;

    void WriteNumber(double value) {
        if (!nearest_rounding_) {
            // Preserve the stream's directed-rounding behavior for callers
            // that changed their floating-point environment.
            output_ << value;
            return;
        }
        // A finite double at 17 significant digits needs at most 24 bytes.
        // Flush before conversion so every field fits without temporary strings.
        if (buffer_.data() + buffer_.size() - cursor_ < 32) Flush();
        if constexpr (sizeof(double) == sizeof(std::uint64_t) && std::numeric_limits<double>::is_iec559 &&
                      std::numeric_limits<double>::radix == 2 && std::numeric_limits<double>::digits == 53) {
            // Inspect the representation so zero detection avoids subnormal arithmetic.
            std::uint64_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            // A single low-bit screen selects zeros and coarse significands.
            if (static_cast<std::uint32_t>(bits) == 0) {
                if ((bits << 1) == 0) {
                    if (bits >> 63) *cursor_++ = '-';
                    *cursor_++ = '0';
                    return;
                }
                const unsigned exponent = static_cast<unsigned>((bits >> 52) & 0x7ff);
                // Binary exponents -2..50 bound the shift for value * 4.
                if (exponent - 1021 <= 52) {
                    const unsigned shift = 1073 - exponent;
                    if ((bits & ((std::uint64_t{1} << shift) - 1)) == 0) {
                        const std::uint64_t significand = (bits & 0x000fffffffffffffULL) | (std::uint64_t{1} << 52);
                        const std::uint64_t scaled = significand >> shift;
                        // Exact quarter steps up to 1e15 fit precision-17 fixed notation.
                        if (scaled <= 4000000000000000ULL) {
                            if (bits >> 63) *cursor_++ = '-';
                            const auto converted = std::to_chars(cursor_, buffer_.data() + buffer_.size(), scaled / 4);
                            if (converted.ec != std::errc{}) throw std::runtime_error("CSV number conversion failed");
                            cursor_ = converted.ptr;
                            const unsigned fraction = static_cast<unsigned>(scaled & 3);
                            if (fraction) {
                                *cursor_++ = '.';
                                if (fraction != 2) *cursor_++ = fraction == 1 ? '2' : '7';
                                *cursor_++ = '5';
                            }
                            return;
                        }
                    }
                }
            }
        }
        const auto converted =
            std::to_chars(cursor_, buffer_.data() + buffer_.size(), value, std::chars_format::general, 17);
        if (converted.ec != std::errc{}) throw std::runtime_error("CSV number conversion failed");
        cursor_ = converted.ptr;
    }

    void WriteSeparator(char separator) {
        if (!nearest_rounding_) {
            output_.put(separator);
            return;
        }
        if (cursor_ == buffer_.data() + buffer_.size()) Flush();
        *cursor_++ = separator;
    }

    void Flush() {
        if (cursor_ != buffer_.data()) {
            output_.write(buffer_.data(), cursor_ - buffer_.data());
            cursor_ = buffer_.data();
            if (!output_) throw CsvOutputFailure{};
        }
    }

private:
    std::ostream& output_;
    const bool nearest_rounding_;
    // Numeric scratch has a fixed size, independent of joint and sample counts.
    std::array<char, 16384> buffer_;
    char* cursor_{buffer_.data()};
};

template <bool CheckShortInteger>
bool ParseCsvRow(std::string& line, std::vector<double>& values, std::size_t line_number, double& previous_time) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const char* cursor = line.data();
    const char* end = cursor + line.size();
    if (cursor == end) return false;

    // Ordinary decimals stop at the next comma directly in from_chars,
    // avoiding a separate delimiter scan without changing the buffer or locale.
    // Keep hexadecimal conversion bounded to preserve its exponent checks.
    // Preserve leading ASCII whitespace, explicit signs and 0x hexadecimal syntax.
    std::size_t column = 0;
    while (true) {
        if (column == values.size()) {
            throw std::runtime_error("dataset row has the wrong field count at line " + std::to_string(line_number));
        }
        const char* number = cursor;
        while (number != end && (*number == ' ' || (*number >= '\t' && *number <= '\r'))) ++number;
        const bool negative = number != end && *number == '-';
        if (number != end && (*number == '+' || *number == '-')) ++number;
        const char* field_end = end;
        auto format = std::chars_format::general;
        if (end - number >= 2 && number[0] == '0' && (number[1] == 'x' || number[1] == 'X')) {
            field_end = std::find(cursor, end, ',');
            number += 2;
            format = std::chars_format::hex;
        }
        const auto location = [&]() {
            return " at line " + std::to_string(line_number) + ", column " + std::to_string(column + 1);
        };
        if (number == field_end || *number == ',' || *number == '+' || *number == '-') {
            throw std::invalid_argument("CSV numeric field is empty or invalid" + location());
        }
        if (format == std::chars_format::hex) {
            auto exponent = std::find_if(number, field_end, [](char value) { return value == 'p' || value == 'P'; });
            if (exponent != field_end) {
                ++exponent;
                if (exponent != field_end && (*exponent == '+' || *exponent == '-')) ++exponent;
                // Some from_chars implementations accept a repeated exponent
                // sign such as p+-2. Require a digit after the optional sign.
                if (exponent == field_end || *exponent < '0' || *exponent > '9')
                    throw std::invalid_argument("CSV hexadecimal exponent is invalid" + location());
            }
        }
        double value = 0.0;
        const unsigned digit = static_cast<unsigned char>(*number) - '0';
        std::from_chars_result conversion;
        if (CheckShortInteger && digit <= 9 && (number + 1 == field_end || number[1] == ',')) {
            value = static_cast<double>(digit);
            conversion = {number + 1, std::errc{}};
        } else if (CheckShortInteger && format == std::chars_format::general && digit <= 9 && field_end - number >= 2 &&
                   number[1] >= '0' && number[1] <= '9' && (number + 2 == field_end || number[2] == ',')) {
            value = static_cast<double>(10 * digit + (number[1] - '0'));
            conversion = {number + 2, std::errc{}};
        } else {
            conversion = std::from_chars(number, field_end, value, format);
        }
        if (format == std::chars_format::general) field_end = conversion.ptr;
        if (conversion.ec == std::errc::invalid_argument) {
            throw std::invalid_argument("CSV numeric field is empty or invalid" + location());
        }
        if (conversion.ec == std::errc::result_out_of_range) {
            throw std::out_of_range("CSV numeric field is out of range" + location());
        }
        if (conversion.ptr != field_end || (field_end != end && *field_end != ',') || !std::isfinite(value)) {
            throw std::runtime_error("CSV numeric field is invalid" + location());
        }
        values[column++] = negative ? -value : value;
        if (field_end == end) break;
        cursor = field_end + 1;
    }
    if (column != values.size()) {
        throw std::runtime_error("dataset row has the wrong field count at line " + std::to_string(line_number));
    }
    if (values[0] <= previous_time) {
        throw std::runtime_error("CSV timestamp must be strictly increasing at line " + std::to_string(line_number));
    }
    previous_time = values[0];
    return true;
}

class CsvInput {
public:
    CsvInput(const std::string& path, std::initializer_list<const char*> following_prefixes, const char* kind)
        : input_(path), path_(path), kind_(kind) {
        if (path.empty()) throw std::invalid_argument(std::string(kind) + " input path must not be empty");
        if (!input_) throw std::runtime_error("cannot open " + std::string(kind) + " input: " + path);
        if (!ReadCsvHeader(input_, line_, separator_)) throw std::runtime_error(std::string(kind) + " CSV is empty");
        const auto header = SplitCsvHeader(line_);
        const auto groups = 1 + following_prefixes.size();
        if (header.size() <= groups || header[0] != "time_s" || (header.size() - 1) % groups != 0)
            throw std::runtime_error(std::string(kind) + " CSV header has an invalid shape");
        const auto dof = (header.size() - 1) / groups;
        const auto maximum_values = std::min(static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max()),
                                             std::numeric_limits<std::size_t>::max() / sizeof(double));
        if (header.size() > maximum_values) throw std::overflow_error(std::string(kind) + " CSV has too many columns");
        joint_names.reserve(dof);
        for (std::size_t joint = 0; joint < dof; ++joint) {
            const auto& field = header[1 + joint];
            if (field.rfind("q/", 0) != 0 || field.size() <= 2) throw std::runtime_error("invalid q column name");
            joint_names.emplace_back(field.substr(2));
        }
        std::size_t column = 1 + dof;
        for (std::string_view prefix : following_prefixes)
            for (const auto& joint : joint_names) {
                const auto field = header[column++];
                if (field.substr(0, prefix.size()) != prefix || field.substr(prefix.size()) != joint)
                    throw std::runtime_error(std::string(kind) + " CSV columns do not share the same joint order");
            }
        ValidateCsvJointNames(joint_names);
        values.resize(header.size());
    }

    bool ReadRow() {
        while (std::getline(input_, line_, separator_)) {
            ++line_number_;
            // Choose integer shortcuts once per row; both paths enforce the
            // same grammar. Divide the byte count to avoid a column-count product.
            const bool parsed = line_.size() / 4 < values.size()
                                    ? ParseCsvRow<true>(line_, values, line_number_, previous_time_)
                                    : ParseCsvRow<false>(line_, values, line_number_, previous_time_);
            if (parsed) return true;
        }
        if (input_.bad() || !input_.eof())
            throw std::runtime_error("failed while reading " + std::string(kind_) + ": " + path_);
        return false;
    }

    std::vector<std::string> joint_names;
    std::vector<double> values;

private:
    std::ifstream input_;
    // Each public read call keeps this reader local, within the path argument's lifetime.
    const std::string& path_;
    const char* kind_;
    std::string line_;
    char separator_;
    std::size_t line_number_{1};
    double previous_time_{-std::numeric_limits<double>::infinity()};
};

template <typename SampleAt>
void WriteProcessedCsv(const std::vector<std::string>& names,
                       std::size_t count,
                       const std::string& path,
                       SampleAt sample_at) {
    auto output = OpenCsvOutput(path, names, {"q/", "dq/", "ddq/", "tau/"}, "dataset");
    try {
        CsvNumericOutput numeric(output);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& sample = sample_at(i);
            numeric.WriteNumber(sample.time_seconds);
            for (const auto* values : {&sample.position, &sample.velocity, &sample.acceleration, &sample.torque}) {
                for (Eigen::Index index = 0; index < values->size(); ++index) {
                    numeric.WriteSeparator(',');
                    numeric.WriteNumber((*values)[index]);
                }
            }
            numeric.WriteSeparator('\n');
        }
        numeric.Flush();
    } catch (const CsvOutputFailure&) {
        // Report the failure through the existing close check below.
    }
    output.close();
    if (!output) throw std::runtime_error("failed while writing dataset: " + path);
}

}  // namespace

void WriteRawDatasetCsv(const RawDataset& dataset, const std::string& path) {
    std::string reason;
    if (!dataset.Validate(&reason)) throw std::invalid_argument("invalid raw dataset: " + reason);
    auto output = OpenCsvOutput(path, dataset.joint_names, {"q/", "tau/"}, "raw dataset");
    try {
        CsvNumericOutput numeric(output);
        for (Eigen::Index row = 0; row < dataset.time_seconds.size(); ++row) {
            numeric.WriteNumber(dataset.time_seconds[row]);
            for (const auto* values : {&dataset.position, &dataset.torque})
                for (Eigen::Index joint = 0; joint < values->cols(); ++joint) {
                    numeric.WriteSeparator(',');
                    numeric.WriteNumber((*values)(row, joint));
                }
            numeric.WriteSeparator('\n');
        }
        numeric.Flush();
    } catch (const CsvOutputFailure&) {
        // Report the failure through the existing close check below.
    }
    output.close();
    if (!output) throw std::runtime_error("failed while writing raw dataset: " + path);
}

RawDataset ReadRawDatasetCsv(const std::string& path) {
    CsvInput input(path, {"tau/"}, "raw dataset");
    RawDataset dataset;
    dataset.joint_names = std::move(input.joint_names);
    const std::size_t dof = dataset.joint_names.size();
    const auto maximum_values = std::min(static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max()),
                                         std::numeric_limits<std::size_t>::max() / sizeof(double));
    struct Chunk {
        Chunk(Eigen::Index capacity, Eigen::Index columns)
            : time(capacity), position(capacity, columns), torque(capacity, columns) {}
        Eigen::VectorXd time;
        Eigen::MatrixXd position, torque;
        Eigen::Index used{0};
    };
    std::vector<Chunk> chunks;
    // Small files start with eight rows. Larger chunks are capped by both row
    // count and coefficient count, bounding excess capacity without a file pass.
    const Eigen::Index maximum_chunk_rows =
        std::max<Eigen::Index>(1, std::min<Eigen::Index>(4096, 65536 / static_cast<Eigen::Index>(input.values.size())));
    const auto columns = static_cast<Eigen::Index>(dof);
    std::size_t row_count = 0;
    const auto& values = input.values;
    while (input.ReadRow()) {
        if (row_count >= maximum_values / values.size()) {
            throw std::overflow_error("raw dataset CSV contains too many values");
        }
        if (chunks.empty() || chunks.back().used == chunks.back().time.size()) {
            const Eigen::Index capacity =
                std::min<Eigen::Index>(maximum_chunk_rows, chunks.empty() ? 8 : 2 * chunks.back().time.size());
            chunks.emplace_back(capacity, columns);
        }
        auto& chunk = chunks.back();
        chunk.time[chunk.used] = values[0];
        chunk.position.row(chunk.used) = Eigen::Map<const Eigen::RowVectorXd>(values.data() + 1, columns);
        chunk.torque.row(chunk.used) = Eigen::Map<const Eigen::RowVectorXd>(values.data() + 1 + dof, columns);
        ++chunk.used;
        ++row_count;
    }
    // Header validation and ParseCsvRow already enforce names, dimensions,
    // finite fields and strict timestamps. Only the minimum row count remains.
    if (row_count < 3)
        throw std::runtime_error(
            "raw dataset CSV is invalid: raw dataset dimensions are inconsistent or values are non-finite");
    // Materialize one field at a time and release consumed chunks immediately.
    // This avoids retaining a complete flat parse buffer alongside all outputs.
    const auto samples = static_cast<Eigen::Index>(row_count);
    const auto materialize = [&](auto& output, auto field) {
        output.resize(samples, (chunks.front().*field).cols());
        Eigen::Index offset = 0;
        for (auto& chunk : chunks) {
            auto& values = chunk.*field;
            output.middleRows(offset, chunk.used) = values.topRows(chunk.used);
            offset += chunk.used;
            values.resize(0, values.cols());
        }
    };
    materialize(dataset.time_seconds, &Chunk::time);
    materialize(dataset.position, &Chunk::position);
    materialize(dataset.torque, &Chunk::torque);
    return dataset;
}

void WriteDatasetCsv(const Dataset& dataset, const std::string& path) {
    std::string reason;
    if (!dataset.Validate(&reason)) throw std::invalid_argument("invalid dataset: " + reason);
    WriteProcessedCsv(dataset.joint_names, dataset.samples.size(), path,
                      [&](std::size_t i) -> const Sample& { return dataset.samples[i]; });
}

void WriteGeneratedDatasetCsv(const std::vector<std::string>& joint_names,
                              std::size_t sample_count,
                              const std::function<void(std::size_t, Sample&)>& generate,
                              const std::string& path) {
    if (!detail::HasUniqueNonemptyNames(joint_names) || !sample_count || !generate) {
        throw std::invalid_argument("expected unique non-empty joint names, a positive sample count and a generator");
    }
    Sample sample;
    double previous = -std::numeric_limits<double>::infinity();
    std::string reason;
    WriteProcessedCsv(joint_names, sample_count, path, [&](std::size_t i) -> const Sample& {
        generate(i, sample);
        if (!detail::ValidateSample(sample, joint_names.size(), previous, &reason)) {
            throw std::invalid_argument("invalid generated sample " + std::to_string(i) + ": " + reason);
        }
        previous = sample.time_seconds;
        return sample;
    });
}

Dataset ReadDatasetCsv(const std::string& path) {
    CsvInput input(path, {"dq/", "ddq/", "tau/"}, "dataset");
    Dataset dataset;
    dataset.joint_names = std::move(input.joint_names);
    const std::size_t dof = dataset.dof();
    const auto& values = input.values;
    while (input.ReadRow()) {
        auto& sample = dataset.samples.emplace_back();
        sample.time_seconds = values[0];
        std::array<Eigen::VectorXd*, 4> vectors{&sample.position, &sample.velocity, &sample.acceleration,
                                                &sample.torque};
        for (std::size_t group = 0; group < vectors.size(); ++group) {
            *vectors[group] =
                Eigen::Map<const Eigen::VectorXd>(values.data() + 1 + group * dof, static_cast<Eigen::Index>(dof));
        }
    }
    // CsvInput has already checked joint names, row widths, finite values
    // and timestamp order. A header alone does not make a dataset.
    if (dataset.samples.empty()) throw std::runtime_error("dataset CSV is invalid: dataset must contain samples");
    return dataset;
}

}  // namespace robot_identification
