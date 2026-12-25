// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/common/inlined_containers.h"
#include "core/common/parse_string.h"
#include "core/framework/endian_utils.h"
#include "core/framework/prepacked_weights.h"
#include "core/framework/prepacked_weights_container.h"
#include "core/framework/tensor.h"
#include "core/framework/tensorprotoutils.h"
#if defined(ENABLE_D3D12_FILE_LOADING)
#include "core/framework/external_data_loader.h"
#endif
#include "core/graph/onnx_protobuf.h"
#include "test/util/include/asserts.h"
#include "test/util/include/temp_dir.h"
#include "file_util.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <utility>

#include "gtest/gtest.h"
#include "gmock/gmock.h"

#ifdef _WIN32
#include <Windows.h>
#include "core/platform/windows/env.h"
#endif

using namespace ::onnxruntime::utils;
using namespace ONNX_NAMESPACE;

namespace onnxruntime {
namespace test {

constexpr bool TensorProtoElementSizesAreConstexpr() {
  constexpr std::array<size_t, TensorProto_DataType_DataType_ARRAYSIZE> expected_sizes{
      0,                 // UNDEFINED
      sizeof(float),     // FLOAT
      sizeof(uint8_t),   // UINT8
      sizeof(int8_t),    // INT8
      sizeof(uint16_t),  // UINT16
      sizeof(int16_t),   // INT16
      sizeof(int32_t),   // INT32
      sizeof(int64_t),   // INT64
      0,                 // STRING
      sizeof(uint8_t),   // BOOL
      sizeof(uint16_t),  // FLOAT16
      sizeof(double),    // DOUBLE
      sizeof(uint32_t),  // UINT32
      sizeof(uint64_t),  // UINT64
      sizeof(float),     // COMPLEX64
      sizeof(double),    // COMPLEX128
      sizeof(uint16_t),  // BFLOAT16
      sizeof(uint8_t),   // FLOAT8E4M3FN
      sizeof(uint8_t),   // FLOAT8E4M3FNUZ
      sizeof(uint8_t),   // FLOAT8E5M2
      sizeof(uint8_t),   // FLOAT8E5M2FNUZ
      sizeof(uint8_t),   // UINT4
      sizeof(uint8_t),   // INT4
      sizeof(uint8_t),   // FLOAT4E2M1
      sizeof(uint8_t),   // FLOAT8E8M0
      sizeof(uint8_t),   // UINT2
      sizeof(uint8_t),   // INT2
      sizeof(uint8_t),   // FLOAT6E2M3
      sizeof(uint8_t),   // FLOAT6E3M2
  };

  for (size_t index = 0; index < expected_sizes.size(); ++index) {
    if (GetElementSizeOfTensor(static_cast<TensorProto_DataType>(index)) != expected_sizes[index]) {
      return false;
    }
  }

  return GetElementSizeOfTensor(static_cast<TensorProto_DataType>(-1)) == 0 &&
         GetElementSizeOfTensor(static_cast<TensorProto_DataType>(expected_sizes.size())) == 0;
}

static_assert(TensorProtoElementSizesAreConstexpr());

// if `expected_error_message_substring` is nullptr, parsing is expected to be successful
static void TestExternalDataInfoParsingOffsetAndLengthWithStrings(
    std::string_view offset_str,
    std::string_view length_str,
    const char* expected_error_message_substring = nullptr) {
  SCOPED_TRACE(MakeString("offset: \"", offset_str, "\", length: \"", length_str, "\""));

  ONNX_NAMESPACE::TensorProto tensor_proto;
  const std::filesystem::path kExternalDataPath("test.bin");

  tensor_proto.set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation::TensorProto_DataLocation_EXTERNAL);

  auto* location_entry = tensor_proto.add_external_data();
  location_entry->set_key("location");
  location_entry->set_value(ToUTF8String(kExternalDataPath.native()));

  auto* offset_entry = tensor_proto.add_external_data();
  offset_entry->set_key("offset");
  offset_entry->set_value(offset_str.data(), offset_str.size());

  auto* length_entry = tensor_proto.add_external_data();
  length_entry->set_key("length");
  length_entry->set_value(length_str.data(), length_str.size());

  std::unique_ptr<ExternalDataInfo> external_data_info{};
  const auto create_status = ExternalDataInfo::Create(tensor_proto.external_data(), external_data_info);
  if (expected_error_message_substring) {
    ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(create_status, expected_error_message_substring);
    return;
  }
  ASSERT_STATUS_OK(create_status);

  // if we got this far, assume that offset_str and length_str are able to be parsed.
  const auto expected_offset = ParseStringWithClassicLocale<ExternalDataInfo::OFFSET_TYPE>(offset_str);
  const auto expected_length = ParseStringWithClassicLocale<size_t>(length_str);

  ASSERT_EQ(external_data_info->GetOffset(), expected_offset);
  ASSERT_EQ(external_data_info->GetLength(), expected_length);
}

// if `expected_error_message_substring` is nullptr, parsing is expected to be successful
static void TestExternalDataInfoParsingOffsetAndLength(intmax_t offset,
                                                       uintmax_t length,
                                                       const char* expected_error_message_substring = nullptr) {
  TestExternalDataInfoParsingOffsetAndLengthWithStrings(std::to_string(offset), std::to_string(length),
                                                        expected_error_message_substring);
}

TEST(TensorProtoUtilsTest, ParseExternalDataInfoOffsetAndLength) {
  TestExternalDataInfoParsingOffsetAndLength(0, 0);

  TestExternalDataInfoParsingOffsetAndLength(0, 1024);
  TestExternalDataInfoParsingOffsetAndLength(0, std::numeric_limits<size_t>::max());

  TestExternalDataInfoParsingOffsetAndLength(1024, 1024);
  TestExternalDataInfoParsingOffsetAndLength(std::numeric_limits<ExternalDataInfo::OFFSET_TYPE>::max(), 1024);

  {
    // assuming that this value is too large to fit in either size_t or ExternalDataInfo::OFFSET_TYPE
    const std::string_view two_to_the_65th_power = "36893488147419103232";
    const std::string_view zero = "0";
    TestExternalDataInfoParsingOffsetAndLengthWithStrings(two_to_the_65th_power, zero, "Failed to parse value");
    TestExternalDataInfoParsingOffsetAndLengthWithStrings(zero, two_to_the_65th_power, "Failed to parse value");
  }

  // TODO should ExternalDataInfo::Create() also reject negative offset values?
}

TEST(TensorProtoUtilsTest, ExternalDataInfoRejectsDuplicateLocations) {
  const std::string memory_tag = ToUTF8String(utils::kTensorProtoNativeEndianMemoryAddressTag);
  const std::array<std::pair<std::string, std::string>, 3> locations{{
      {"data.bin", "data.bin"},
      {"data.bin", memory_tag},
      {memory_tag, "data.bin"},
  }};

  for (const auto& [first_location, second_location] : locations) {
    ONNX_NAMESPACE::TensorProto tensor_proto;
    tensor_proto.set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);
    auto* first = tensor_proto.add_external_data();
    first->set_key("location");
    first->set_value(first_location);
    auto* second = tensor_proto.add_external_data();
    second->set_key("location");
    second->set_value(second_location);

    std::unique_ptr<ExternalDataInfo> external_data_info;
    const Status status = ExternalDataInfo::Create(tensor_proto.external_data(), external_data_info);
    ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(status, "duplicate 'location'");
  }
}

TEST(TensorProtoUtilsTest, HasExternalDataInMemoryChecksAllLocations) {
  auto make_tensor = [](const std::string& first_location, const std::string& second_location) {
    ONNX_NAMESPACE::TensorProto tensor_proto;
    tensor_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    tensor_proto.set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);
    auto* first = tensor_proto.add_external_data();
    first->set_key("location");
    first->set_value(first_location);
    auto* second = tensor_proto.add_external_data();
    second->set_key("location");
    second->set_value(second_location);
    return tensor_proto;
  };

  const std::string memory_tag = ToUTF8String(utils::kTensorProtoNativeEndianMemoryAddressTag);
  EXPECT_TRUE(utils::HasExternalDataInMemory(make_tensor("data.bin", memory_tag)));
  EXPECT_TRUE(utils::HasExternalDataInMemory(make_tensor(memory_tag, "data.bin")));
  EXPECT_TRUE(utils::HasExternalDataInMemory(make_tensor(memory_tag, "")));
}

// Test ExternalData functionality
TEST(TensorProtoUtilsTest, SetExternalDataInformation) {
  ONNX_NAMESPACE::TensorProto tensor_proto;
  const std::filesystem::path kExternalDataPath("test.bin");
  constexpr const int64_t init_offset = 100;
  constexpr const size_t init_length = 200;

  ExternalDataInfo::SetExternalLocationToProto(kExternalDataPath, init_offset, init_length, tensor_proto);

  ASSERT_EQ(tensor_proto.data_location(), ONNX_NAMESPACE::TensorProto_DataLocation::TensorProto_DataLocation_EXTERNAL);
  ASSERT_EQ(tensor_proto.external_data_size(), 3);
  ASSERT_EQ(tensor_proto.external_data(0).key(), "location");
  ASSERT_EQ(tensor_proto.external_data(0).value(), ToUTF8String(kExternalDataPath.native()));
  ASSERT_EQ(tensor_proto.external_data(1).key(), "offset");
  ASSERT_EQ(tensor_proto.external_data(1).value(), std::to_string(init_offset));
  ASSERT_EQ(tensor_proto.external_data(2).key(), "length");
  ASSERT_EQ(tensor_proto.external_data(2).value(), std::to_string(init_length));

  PrepackedKeyToBlobMap key_to_blob;
  constexpr bool save_mode_on = true;
  PrepackedWeightsForGraph prepacked_for_graph(key_to_blob, save_mode_on);
  PrePackedWeights prepacked_weights;
  const std::string init_name = "test_initializer";
  const std::string blob_key = "test_key";

  std::array<float, 2> kData = {1.2345f, 2.4690f};
  const size_t buffer_size = kData.size() * sizeof(float);

  prepacked_weights.buffers_.push_back(BufferUniquePtr(kData.data(), BufferDeleter(nullptr)));
  prepacked_weights.buffer_sizes_.push_back(buffer_size);
  // Write a second entry like this
  prepacked_weights.buffers_.push_back(BufferUniquePtr(kData.data(), BufferDeleter(nullptr)));
  prepacked_weights.buffer_sizes_.push_back(buffer_size);

  prepacked_for_graph.WritePackedMaybeForSave(init_name, blob_key, std::move(prepacked_weights));

  constexpr const int64_t starting_offset = 300;
  int64_t external_offset = starting_offset;
  std::stringstream ss;
  const auto* blobs_for_weight = prepacked_for_graph.GetKeysForWeightForSaving(init_name);
  ASSERT_TRUE(blobs_for_weight != nullptr);
  InlinedHashSet<std::string> blob_keys{blobs_for_weight->begin(), blobs_for_weight->end()};
  ASSERT_TRUE(ExternalDataInfo::WritePrepackedToFileAndAddToProto(prepacked_for_graph,
                                                                  blob_keys,
                                                                  false, 1024 * 1024, 0,
                                                                  ss, external_offset,
                                                                  tensor_proto));

  auto external_data_info = std::make_unique<ExternalDataInfo>();
  ASSERT_STATUS_OK(ExternalDataInfo::Create(tensor_proto.external_data(), external_data_info));

  // This should have prepacked_data entry with two blobs for a single key.
  ASSERT_TRUE(external_data_info->HasPrepackedInfo());
  auto prepacked_infos = external_data_info->TakePrepackedInfos();
  ASSERT_EQ(prepacked_infos.size(), 1U);
  ASSERT_TRUE(prepacked_infos.count(blob_key) > 0);

  int64_t final_offset = starting_offset;
  constexpr int64_t alignment = kAllocAlignment;
  for (const auto& blob_info : prepacked_infos[blob_key]) {
    final_offset = (final_offset + alignment - 1) / alignment * alignment;
    int64_t offset = std::get<0>(blob_info);
    ASSERT_EQ(offset, final_offset);
    size_t length = std::get<1>(blob_info);
    std::string checksum = std::get<2>(blob_info);  // currently "0"
    final_offset = offset + length;
    ASSERT_EQ(length, buffer_size);
    ASSERT_EQ(checksum, "0");
  }
  ASSERT_EQ(final_offset, external_offset);
}

TEST(TensorProtoUtilsTest, PrepackedExternalDataHasDeterministicAlignedLayout) {
  PrepackedKeyToBlobMap key_to_blob;
  PrepackedWeightsForGraph prepacked_for_graph{key_to_blob, true};
  std::array<std::string, 3> data{"aaa", "bbbbbbbbb", "ccccc"};
  const std::array<std::string, 3> keys{"a", "b", "c"};
  for (size_t i = 0; i < keys.size(); ++i) {
    PrePackedWeights weights;
    weights.buffers_.push_back(BufferUniquePtr(data[i].data(), BufferDeleter(nullptr)));
    weights.buffer_sizes_.push_back(data[i].size());
    prepacked_for_graph.WritePackedMaybeForSave("weight", keys[i], std::move(weights));
  }

  const std::string expected_bytes =
      std::string(256, '\0') + data[0] + std::string(765, '\0') + data[1] + std::string(1015, '\0') + data[2];
  const std::array<std::string, 3> expected_entries{"a|256;3;0", "b|1024;9;0", "c|2048;5;0"};
  for (bool reverse : {false, true}) {
    for (size_t capacity : {3u, 32u}) {
      SCOPED_TRACE(reverse);
      SCOPED_TRACE(capacity);
      InlinedHashSet<std::string> blob_keys;
      blob_keys.reserve(capacity);
      for (size_t i = 0; i < keys.size(); ++i) {
        blob_keys.insert(keys[reverse ? keys.size() - 1 - i : i]);
      }
      std::stringstream stream;
      stream << std::string(3, '\0');
      int64_t offset = 3;
      TensorProto tensor_proto;
      ASSERT_TRUE(ExternalDataInfo::WritePrepackedToFileAndAddToProto(
          prepacked_for_graph, blob_keys, true, 4, 1024, stream, offset, tensor_proto));
      EXPECT_EQ(offset, 2053);
      EXPECT_EQ(stream.str(), expected_bytes);
      ASSERT_EQ(tensor_proto.external_data_size(), 3);
      for (size_t i = 0; i < keys.size(); ++i) {
        EXPECT_EQ(tensor_proto.external_data(static_cast<int>(i)).key(), "prepacked_" + std::to_string(i));
        EXPECT_EQ(tensor_proto.external_data(static_cast<int>(i)).value(), expected_entries[i]);
      }
    }
  }
}

#if !defined(__wasm__)
TEST(TensorProtoUtilsTest, LoadPrepackedWeightsPreservesAlignment) {
  const TemporaryDirectory temp_dir{ORT_TSTR("prepacked_weights_alignment")};
  const std::filesystem::path model_path = std::filesystem::path(temp_dir.Path()) / "model.onnx";
  const std::filesystem::path data_path = model_path.parent_path() / "weights.bin";
  const std::string payload = "prepacked weight bytes";
  for (size_t offset : {size_t{1}, kAllocAlignment}) {
    SCOPED_TRACE(offset);
    {
      std::ofstream file{data_path, std::ios::binary};
      ASSERT_TRUE(file);
      file << std::string(offset, '\0') << payload;
      ASSERT_TRUE(file);
    }

    TensorProto tensor_proto;
    tensor_proto.set_data_type(TensorProto_DataType_UINT8);
    tensor_proto.add_dims(1);
    ExternalDataInfo::SetExternalLocationToProto("weights.bin", 0, 1, tensor_proto);
    auto* entry = tensor_proto.add_external_data();
    entry->set_key("prepacked_0");
    entry->set_value(MakeString("test_key|", offset, ";", payload.size(), ";0"));
    PrepackedKeyToBlobMap key_to_blob;
    PrepackedWeightsForGraph prepacked{key_to_blob, false};
    ASSERT_STATUS_OK(utils::LoadPrepackedWeightsFromExternalData(
        Env::Default(), model_path, tensor_proto, prepacked));
    const auto* weights = prepacked.GetPrepackedWeights("test_key");
    ASSERT_NE(weights, nullptr);
    ASSERT_EQ(weights->buffers_.size(), size_t{1});
    EXPECT_EQ(reinterpret_cast<uintptr_t>(weights->buffers_[0].get()) % kAllocAlignment, size_t{0});
    ASSERT_EQ(weights->buffer_sizes_[0], payload.size());
    EXPECT_EQ(std::string(static_cast<const char*>(weights->buffers_[0].get()), payload.size()), payload);
  }
}
#endif

TEST(PrepackedWeightsForGraphTest, DiscardReferencesProvidedWeightWhenSaving) {
  constexpr const char* weight_name = "weight";
  constexpr const char* key = "key";
  std::array<uint8_t, 1> discarded_data{1};
  std::array<uint8_t, 1> shared_data{2};

  PrePackedWeights discarded_weights;
  discarded_weights.buffers_.emplace_back(discarded_data.data(), BufferDeleter(nullptr));
  discarded_weights.buffer_sizes_.push_back(discarded_data.size());

  PrePackedWeights shared_weights;
  shared_weights.buffers_.emplace_back(shared_data.data(), BufferDeleter(nullptr));
  shared_weights.buffer_sizes_.push_back(shared_data.size());

  PrepackedKeyToBlobMap key_to_blob;
  PrepackedWeightsForGraph prepacked_for_graph(key_to_blob, true);
  prepacked_for_graph.InsertPrepackedWeights(key, std::move(discarded_weights));

  prepacked_for_graph.DiscardAndReplaceWithReferenceIfSaving(weight_name, key, shared_weights);

  const auto* retained_weights = prepacked_for_graph.GetPrepackedWeights(key);
  ASSERT_NE(retained_weights, nullptr);
  ASSERT_EQ(retained_weights->buffers_.size(), 1U);
  EXPECT_EQ(retained_weights->buffers_[0].get(), shared_data.data());
  const auto* keys_for_weight = prepacked_for_graph.GetKeysForWeightForSaving(weight_name);
  ASSERT_NE(keys_for_weight, nullptr);
  EXPECT_EQ(keys_for_weight->count(key), 1U);
}

TEST(PrepackedWeightsForGraphTest, DiscardRemovesWeightWhenNotSaving) {
  constexpr const char* key = "key";
  std::array<uint8_t, 1> discarded_data{1};
  std::array<uint8_t, 1> shared_data{2};

  PrePackedWeights discarded_weights;
  discarded_weights.buffers_.emplace_back(discarded_data.data(), BufferDeleter(nullptr));

  PrePackedWeights shared_weights;
  shared_weights.buffers_.emplace_back(shared_data.data(), BufferDeleter(nullptr));

  PrepackedKeyToBlobMap key_to_blob;
  PrepackedWeightsForGraph prepacked_for_graph(key_to_blob, false);
  prepacked_for_graph.InsertPrepackedWeights(key, std::move(discarded_weights));

  prepacked_for_graph.DiscardAndReplaceWithReferenceIfSaving("weight", key, shared_weights);

  EXPECT_EQ(prepacked_for_graph.GetPrepackedWeights(key), nullptr);
}

// T must be float for double, and it must match with the 'type' argument
template <typename T>
void TestUnpackFloatTensor(TensorProto_DataType type, const std::filesystem::path& model_path) {
  TensorProto float_tensor_proto;
  float_tensor_proto.set_data_type(type);
  T f[4] = {1.1f, 2.2f, 3.3f, 4.4f};
  constexpr size_t len = sizeof(T) * 4;
  char rawdata[len];
  for (int i = 0; i < 4; ++i) {
    memcpy(rawdata + i * sizeof(T), &(f[i]), sizeof(T));
  }
  utils::SetRawDataInTensorProto(float_tensor_proto, rawdata, len);
  T float_data2[4];
  auto status = UnpackTensor(float_tensor_proto, model_path, float_data2, 4);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(1.1f, float_data2[0]);
  EXPECT_EQ(2.2f, float_data2[1]);
  EXPECT_EQ(3.3f, float_data2[2]);
  EXPECT_EQ(4.4f, float_data2[3]);
}

TEST(TensorProtoUtilsTest, UnpackTensor) {
  TensorProto bool_tensor_proto;
  // Path is required for loading external data.
  // Using empty path here since this test does not test
  // external data utils
  std::filesystem::path model_path;
  bool_tensor_proto.set_data_type(TensorProto_DataType_BOOL);
  bool_tensor_proto.add_int32_data(1);

  bool bool_data[1];
  auto status = UnpackTensor(bool_tensor_proto, model_path, bool_data, 1);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(bool_data[0]);

  float float_data[1];
  status = UnpackTensor(bool_tensor_proto, model_path, float_data, 1);
  EXPECT_FALSE(status.IsOK());

  TestUnpackFloatTensor<float>(TensorProto_DataType_FLOAT, model_path);
  TestUnpackFloatTensor<double>(TensorProto_DataType_DOUBLE, model_path);

  TensorProto string_tensor_proto;
  string_tensor_proto.set_data_type(TensorProto_DataType_STRING);
  string_tensor_proto.add_string_data("a");
  string_tensor_proto.add_string_data("b");

  std::string string_data[2];
  status = UnpackTensor(string_tensor_proto, model_path, string_data, 2);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ("a", string_data[0]);
  EXPECT_EQ("b", string_data[1]);

  status = UnpackTensor(bool_tensor_proto, model_path, string_data, 2);
  EXPECT_FALSE(status.IsOK());
}

namespace {
TensorProto CreateStringTensorProto(std::initializer_list<size_t> payload_sizes) {
  TensorProto tensor_proto;
  tensor_proto.set_name("string_initializer");
  tensor_proto.set_data_type(TensorProto_DataType_STRING);
  tensor_proto.add_dims(static_cast<int64_t>(payload_sizes.size()));

  for (size_t payload_size : payload_sizes) {
    tensor_proto.add_string_data(std::string(payload_size, 'a'));
  }

  return tensor_proto;
}
}  // namespace

TEST(TensorProtoUtilsTest, ValidateEmbeddedStringTensorProtoRejectsOversizedPayload) {
  constexpr size_t kPayloadBudgetBytes = 128;
  constexpr size_t kTestBudgetBytes = sizeof(std::string) + kPayloadBudgetBytes;
  const TensorProto tensor_proto = CreateStringTensorProto({kPayloadBudgetBytes + 1});

  const Status status = ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto, kTestBudgetBytes);

  ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(status, "string_data shape bytes + payload exceeds");
}

TEST(TensorProtoUtilsTest, ValidateEmbeddedStringTensorProtoRejectsCombinedShapeAndPayloadOverflow) {
  constexpr size_t kFirstPayloadBytes = 64;
  constexpr size_t kTestBudgetBytes = 2 * sizeof(std::string) + kFirstPayloadBytes;
  const TensorProto tensor_proto = CreateStringTensorProto({kFirstPayloadBytes, 1});

  // STRING tensors account for the shape-declared bytes and the aggregate payload bytes.
  // The first payload exactly fills the remaining allowance after object storage; the second
  // payload proves that validation uses cumulative accounting.
  const Status status = ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto, kTestBudgetBytes);

  ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(status, "string_data shape bytes + payload exceeds");
}

TEST(TensorProtoUtilsTest, ValidateEmbeddedStringTensorProtoAcceptsExactPayloadLimit) {
  constexpr size_t kPayloadBytes = 17;
  constexpr size_t kTestBudgetBytes = sizeof(std::string) + kPayloadBytes;
  const TensorProto tensor_proto = CreateStringTensorProto({kPayloadBytes});

  ASSERT_STATUS_OK(ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto, kTestBudgetBytes));
}

TEST(TensorProtoUtilsTest, ValidateEmbeddedStringTensorProtoAcceptsNormalPayload) {
  constexpr size_t kTestBudgetBytes = 3 * sizeof(std::string) + 32;
  const TensorProto tensor_proto = CreateStringTensorProto({7, 11, 13});

  ASSERT_STATUS_OK(ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto, kTestBudgetBytes));
}

TEST(TensorProtoUtilsTest, ValidateEmbeddedStringTensorProtoRejectsRawData) {
  TensorProto tensor_proto = CreateStringTensorProto({1});
  tensor_proto.set_raw_data(std::string(sizeof(std::string), '\0'));

  const Status status = ValidateEmbeddedTensorProtoDataSizeAndShape(
      tensor_proto, sizeof(std::string) + 1);

  ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(status, "string tensor can not have raw data");
}

// A bool initializer supplied through raw_data is copied verbatim, so its bytes are not
// restricted to {0, 1}. UnpackTensor must normalize them so downstream consumers (which assume
// canonical bool values) all observe the same result regardless of how they read the byte.
TEST(TensorProtoUtilsTest, UnpackBoolTensorWithRawDataNormalizesToZeroOne) {
  std::filesystem::path model_path;
  TensorProto bool_tensor_proto;
  bool_tensor_proto.set_data_type(TensorProto_DataType_BOOL);
  bool_tensor_proto.add_dims(4);

  // Bytes outside {0, 1}: 0x00 -> 0, 0x01 -> 1, 0x02 -> 1, 0xFF -> 1.
  const unsigned char raw_bytes[] = {0x00, 0x01, 0x02, 0xFF};
  bool_tensor_proto.set_raw_data(std::string(reinterpret_cast<const char*>(raw_bytes), sizeof(raw_bytes)));

  bool bool_data[4];
  auto status = UnpackTensor(bool_tensor_proto, model_path, bool_data, 4);
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();

  const auto* bytes = reinterpret_cast<const unsigned char*>(bool_data);
  EXPECT_EQ(bytes[0], 0);
  EXPECT_EQ(bytes[1], 1);
  EXPECT_EQ(bytes[2], 1);
  EXPECT_EQ(bytes[3], 1);
}

// NormalizeBoolTensorIfNeeded normalizes a CPU bool tensor's bytes to {0, 1} in place. It backs the
// external-initializer device-copy path (session_state_utils.cc), where bool bytes that may be
// non-canonical are normalized in a writable CPU staging copy before being copied to the device.
TEST(TensorProtoUtilsTest, NormalizeBoolTensorIfNeededNormalizesToZeroOne) {
  auto cpu_allocator = std::make_shared<CPUAllocator>();

  // Bool tensor: write non-canonical bytes, then normalize.
  Tensor bool_tensor(DataTypeImpl::GetType<bool>(), TensorShape({4}), cpu_allocator);
  unsigned char* bool_bytes = reinterpret_cast<unsigned char*>(bool_tensor.MutableDataRaw());
  bool_bytes[0] = 0x00;
  bool_bytes[1] = 0x01;
  bool_bytes[2] = 0x02;
  bool_bytes[3] = 0xFF;

  NormalizeBoolTensorIfNeeded(bool_tensor);

  EXPECT_EQ(bool_bytes[0], 0);
  EXPECT_EQ(bool_bytes[1], 1);
  EXPECT_EQ(bool_bytes[2], 1);
  EXPECT_EQ(bool_bytes[3], 1);

  // Non-bool tensor: bytes must be left untouched.
  Tensor int32_tensor(DataTypeImpl::GetType<int32_t>(), TensorShape({3}), cpu_allocator);
  int32_t* int32_data = int32_tensor.MutableData<int32_t>();
  int32_data[0] = 0;
  int32_data[1] = 2;
  int32_data[2] = 255;

  NormalizeBoolTensorIfNeeded(int32_tensor);

  EXPECT_EQ(int32_data[0], 0);
  EXPECT_EQ(int32_data[1], 2);
  EXPECT_EQ(int32_data[2], 255);
}

namespace {
template <typename T>
std::vector<T> CreateValues() {
  return {1, 2, 3, 4};
}

template <>
std::vector<std::string> CreateValues<std::string>() {
  return {"one", "two", "three", "four"};
}

template <>
std::vector<bool> CreateValues() {
  return {true, false, false, true};
}

template <>
std::vector<MLFloat16> CreateValues<MLFloat16>() {
  return {MLFloat16(0.f), MLFloat16(1.f), MLFloat16(2.f), MLFloat16(3.f)};
}

template <>
std::vector<BFloat16> CreateValues<BFloat16>() {
  return {BFloat16(0.f), BFloat16(1.f), BFloat16(2.f), BFloat16(3.f)};
}

template <typename T>
void WriteDataToFile(FILE* fp, const std::vector<T>& test_data) {
  size_t size_in_bytes = test_data.size() * sizeof(T);

  std::vector<unsigned char> data;
  data.resize(size_in_bytes);

  auto src_span = gsl::make_span(test_data.data(), test_data.size());
  auto dst_span = gsl::make_span(data.data(), data.size());

  ASSERT_STATUS_OK(onnxruntime::utils::WriteLittleEndian(src_span, dst_span));
  ASSERT_EQ(size_in_bytes, fwrite(data.data(), 1, size_in_bytes, fp));
}

std::unique_ptr<bool[]> BoolDataFromVector(const std::vector<bool>& test_data) {
  auto arr = std::make_unique<bool[]>(test_data.size());
  std::copy(std::begin(test_data), std::end(test_data), arr.get());
  return arr;
}

// work around std::vector<bool> storing data in bits
template <>
void WriteDataToFile<bool>(FILE* fp, const std::vector<bool>& test_data) {
  auto arr = BoolDataFromVector(test_data);
  size_t size_in_bytes = test_data.size() * sizeof(bool);
  ASSERT_EQ(size_in_bytes, fwrite(arr.get(), 1, size_in_bytes, fp));
}

template <typename T>
void CreateTensorWithExternalData(TensorProto_DataType type, const std::vector<T>& test_data,
                                  std::basic_string<ORTCHAR_T>& filename,
                                  TensorProto& tensor_proto) {
  // Create external data
  FILE* fp;
  CreateTestFile(fp, filename);
  WriteDataToFile(fp, test_data);
  ASSERT_EQ(0, fclose(fp));

  // set the tensor_proto to reference this external data
  onnx::StringStringEntryProto* location = tensor_proto.mutable_external_data()->Add();
  location->set_key("location");
  location->set_value(ToUTF8String(filename));
  tensor_proto.mutable_dims()->Add(test_data.size());
  tensor_proto.set_data_location(onnx::TensorProto_DataLocation_EXTERNAL);
  tensor_proto.set_data_type(type);
}

template <typename T>
void UnpackAndValidate(const TensorProto& tensor_proto, const std::filesystem::path& model_path, const std::vector<T>& test_data) {
  // Unpack tensor with external data
  std::vector<T> val(test_data.size());
  auto st = utils::UnpackTensor(tensor_proto, model_path, val.data(), test_data.size());
  ASSERT_TRUE(st.IsOK()) << st.ErrorMessage();

  // Validate data
  for (size_t i = 0; i < test_data.size(); i++) {
    ASSERT_TRUE(val[i] == test_data[i]);  // need to use ASSERT_TRUE with '==' to handle MFLoat16 and BFloat16
  }
}

template <>
void UnpackAndValidate<bool>(const TensorProto& tensor_proto, const std::filesystem::path& model_path,
                             const std::vector<bool>& test_data) {
  // Unpack tensor with external data
  auto arr = std::make_unique<bool[]>(test_data.size());
  auto st = utils::UnpackTensor(tensor_proto, model_path, arr.get(), test_data.size());
  ASSERT_TRUE(st.IsOK()) << st.ErrorMessage();

  // Validate data
  for (size_t i = 0; i < test_data.size(); i++) {
    ASSERT_TRUE(arr[i] == test_data[i]);
  }
}

template <typename T>
void TestUnpackExternalTensor(TensorProto_DataType type, const std::filesystem::path& model_path) {
  // Create external data
  std::basic_string<ORTCHAR_T> filename(ORT_TSTR("tensor_XXXXXX"));
  TensorProto tensor_proto;
  auto test_data = CreateValues<T>();
  CreateTensorWithExternalData<T>(type, test_data, filename, tensor_proto);
  std::unique_ptr<ORTCHAR_T, decltype(&DeleteFileFromDisk)> file_deleter(const_cast<ORTCHAR_T*>(filename.c_str()),
                                                                         DeleteFileFromDisk);
  UnpackAndValidate(tensor_proto, model_path, test_data);
}
}  // namespace
TEST(TensorProtoUtilsTest, UnpackTensorWithExternalData) {
  std::filesystem::path model_path;
  TestUnpackExternalTensor<float>(TensorProto_DataType_FLOAT, model_path);
  TestUnpackExternalTensor<double>(TensorProto_DataType_DOUBLE, model_path);
  TestUnpackExternalTensor<int32_t>(TensorProto_DataType_INT32, model_path);
  TestUnpackExternalTensor<int8_t>(TensorProto_DataType_INT8, model_path);
  TestUnpackExternalTensor<MLFloat16>(TensorProto_DataType_FLOAT16, model_path);
  TestUnpackExternalTensor<BFloat16>(TensorProto_DataType_BFLOAT16, model_path);
  TestUnpackExternalTensor<bool>(TensorProto_DataType_BOOL, model_path);
}

// A bool initializer supplied through external data is copied verbatim, so its bytes are not
// restricted to {0, 1}. UnpackTensor must normalize them so downstream consumers (which assume
// canonical bool values) all observe the same result regardless of how they read the byte.
TEST(TensorProtoUtilsTest, UnpackBoolTensorWithExternalDataNormalizesToZeroOne) {
  std::filesystem::path model_path;

  // Bytes outside {0, 1}: 0x00 -> 0, 0x01 -> 1, 0x02 -> 1, 0xFF -> 1.
  const unsigned char raw_bytes[] = {0x00, 0x01, 0x02, 0xFF};

  std::basic_string<ORTCHAR_T> filename(ORT_TSTR("bool_tensor_XXXXXX"));
  FILE* fp;
  CreateTestFile(fp, filename);
  ASSERT_EQ(sizeof(raw_bytes), fwrite(raw_bytes, 1, sizeof(raw_bytes), fp));
  ASSERT_EQ(0, fclose(fp));
  std::unique_ptr<ORTCHAR_T, decltype(&DeleteFileFromDisk)> file_deleter(const_cast<ORTCHAR_T*>(filename.c_str()),
                                                                         DeleteFileFromDisk);

  TensorProto bool_tensor_proto;
  onnx::StringStringEntryProto* location = bool_tensor_proto.mutable_external_data()->Add();
  location->set_key("location");
  location->set_value(ToUTF8String(filename));
  bool_tensor_proto.add_dims(4);
  bool_tensor_proto.set_data_location(onnx::TensorProto_DataLocation_EXTERNAL);
  bool_tensor_proto.set_data_type(TensorProto_DataType_BOOL);

  auto arr = std::make_unique<bool[]>(4);
  auto status = utils::UnpackTensor(bool_tensor_proto, model_path, arr.get(), 4);
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();

  const auto* bytes = reinterpret_cast<const unsigned char*>(arr.get());
  EXPECT_EQ(bytes[0], 0);
  EXPECT_EQ(bytes[1], 1);
  EXPECT_EQ(bytes[2], 1);
  EXPECT_EQ(bytes[3], 1);
}

template <typename T>
static NodeProto CreateConstantNode(const std::string& attrib_name, AttributeProto_AttributeType type,
                                    std::function<void(AttributeProto&)> add_data) {
  NodeProto constant_node;
  constant_node.set_op_type("Constant");
  constant_node.add_output("Constant_output");

  AttributeProto& attrib = *constant_node.mutable_attribute()->Add();

  attrib.set_name(attrib_name);
  attrib.set_type(type);
  add_data(attrib);

  return constant_node;
}

template <typename T>
static void TestConstantNodeConversion(const std::string& attrib_name,
                                       AttributeProto_AttributeType type,
                                       std::function<void(AttributeProto&, const std::vector<T>& data)> add_data,
                                       std::function<std::vector<T>(const TensorProto&)> get_data,
                                       int64_t num_elements) {
  auto input = CreateValues<T>();
  if (num_elements == -1) {
    num_elements = static_cast<int64_t>(input.size());
  } else {
    input.resize(num_elements);
  }

  auto c = CreateConstantNode<T>(
      attrib_name, type,
      [&input, &add_data](AttributeProto& attrib) { add_data(attrib, input); });

  TensorProto tp;
  std::filesystem::path model_path;
  EXPECT_STATUS_OK(utils::ConstantNodeProtoToTensorProto(c, model_path, tp));

  EXPECT_THAT(get_data(tp), ::testing::ContainerEq(input));
}

TEST(TensorProtoUtilsTest, ConstantTensorProto) {
  TestConstantNodeConversion<float>(
      "value_float", AttributeProto_AttributeType_FLOAT,
      [](AttributeProto& attrib, const std::vector<float>& data) { attrib.set_f(data[0]); },
      [](const TensorProto& tp) {
        return std::vector<float>(tp.float_data().cbegin(), tp.float_data().cend());
      },
      1);

  TestConstantNodeConversion<float>(
      "value_floats", AttributeProto_AttributeType_FLOATS,
      [](AttributeProto& attrib, const std::vector<float>& data) {
        *attrib.mutable_floats() = {data.cbegin(), data.cend()};
      },
      [](const TensorProto& tp) {
        return std::vector<float>(tp.float_data().cbegin(), tp.float_data().cend());
      },
      -1);

  TestConstantNodeConversion<int64_t>(
      "value_int", AttributeProto_AttributeType_INT,
      [](AttributeProto& attrib, const std::vector<int64_t>& data) { attrib.set_i(data[0]); },
      [](const TensorProto& tp) {
        return std::vector<int64_t>(tp.int64_data().cbegin(), tp.int64_data().cend());
      },
      1);

  TestConstantNodeConversion<int64_t>(
      "value_ints", AttributeProto_AttributeType_INTS,
      [](AttributeProto& attrib, const std::vector<int64_t>& data) {
        *attrib.mutable_ints() = {data.cbegin(), data.cend()};
      },
      [](const TensorProto& tp) {
        return std::vector<int64_t>(tp.int64_data().cbegin(), tp.int64_data().cend());
      },
      -1);

  TestConstantNodeConversion<std::string>(
      "value_string", AttributeProto_AttributeType_STRING,
      [](AttributeProto& attrib, const std::vector<std::string>& data) { attrib.set_s(data[0]); },
      [](const TensorProto& tp) {
        return std::vector<std::string>(tp.string_data().cbegin(), tp.string_data().cend());
      },
      1);

  TestConstantNodeConversion<std::string>(
      "value_strings", AttributeProto_AttributeType_STRINGS,
      [](AttributeProto& attrib, const std::vector<std::string>& data) {
        // for (const auto& s : data)
        *attrib.mutable_strings() = {data.cbegin(), data.cend()};
      },
      [](const TensorProto& tp) {
        return std::vector<std::string>(tp.string_data().cbegin(), tp.string_data().cend());
      },
      -1);

  // sparse_tensor is covered by SparseTensorConversionTests.TestConstantNodeConversion
}

template <typename T>
static NodeProto CreateConstantNodeWithExternalData(TensorProto_DataType type, PathString& tensor_filename,
                                                    const std::vector<T>& test_data) {
  NodeProto constant_node;
  constant_node.set_op_type("Constant");
  constant_node.add_output("Constant_output");

  AttributeProto& attrib = *constant_node.mutable_attribute()->Add();
  attrib.set_name("attrib");
  attrib.set_type(AttributeProto_AttributeType_TENSOR);

  TensorProto& tp = *attrib.mutable_t();
  CreateTensorWithExternalData<T>(type, test_data, tensor_filename, tp);

  return constant_node;
}

template <typename T>
static void TestConstantNodeConversionWithExternalData(TensorProto_DataType type) {
  // Create a constant node with external data
  auto test_data = CreateValues<T>();
  std::filesystem::path model_path;
  PathString tensor_filename(ORT_TSTR("tensor_XXXXXX"));
  auto c = CreateConstantNodeWithExternalData<T>(type, tensor_filename, test_data);
  std::unique_ptr<ORTCHAR_T, decltype(&DeleteFileFromDisk)> file_deleter(const_cast<ORTCHAR_T*>(tensor_filename.c_str()),
                                                                         DeleteFileFromDisk);

  // Convert NodeProto to tensorproto (with external data)
  TensorProto tp;
  EXPECT_STATUS_OK(utils::ConstantNodeProtoToTensorProto(c, model_path, tp));

  // Unpack tensor and validate the data
  std::vector<T> val(test_data.size());
  auto st = utils::UnpackTensor(tp, model_path, val.data(), test_data.size());
  ASSERT_TRUE(st.IsOK()) << st.ErrorMessage();

  for (size_t i = 0; i < test_data.size(); i++) {
    ASSERT_EQ(val[i], test_data[i]);
  }
}

TEST(TensorProtoUtilsTest, ConstantTensorProtoWithExternalData) {
  TestConstantNodeConversionWithExternalData<float>(TensorProto_DataType_FLOAT);
  TestConstantNodeConversionWithExternalData<double>(TensorProto_DataType_DOUBLE);
}

// Test fixture for creating temporary directories and files for path validation tests.
class PathValidationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Create a temporary directory for the tests.
    base_dir_ = std::filesystem::temp_directory_path() / "PathValidationTest";
    outside_dir_ = std::filesystem::temp_directory_path() / "outside";
    std::filesystem::create_directories(base_dir_);
    std::filesystem::create_directories(outside_dir_);
  }

  void TearDown() override {
    // Clean up the temporary directory.
    std::filesystem::remove_all(base_dir_);
    std::filesystem::remove_all(outside_dir_);

    for (const auto& other_dir : other_dirs_) {
      std::filesystem::remove_all(other_dir);
    }

    for (const auto& other_file : other_files_) {
      std::filesystem::remove(other_file);
    }
  }

  // Create directory that will be removed during test teardown.
  void CreateDirectories(std::filesystem::path dir) {
    std::filesystem::create_directories(dir);
    other_dirs_.push_back(std::move(dir));
  }

  // Create empty file that will be removed during test teardown.
  void CreateEmptyFile(std::filesystem::path file_path) {
    std::ofstream{file_path};
    other_files_.push_back(std::move(file_path));
  }

  std::filesystem::path base_dir_;
  std::filesystem::path outside_dir_;
  std::vector<std::filesystem::path> other_dirs_;
  std::vector<std::filesystem::path> other_files_;
};

TEST_F(PathValidationTest, ValidateExternalDataPathRejectsMemoryTags) {
  for (const auto* memory_tag : {utils::kTensorProtoLittleEndianMemoryAddressTag,
                                 utils::kTensorProtoNativeEndianMemoryAddressTag}) {
    const Status status = utils::ValidateExternalDataPathFromDir(base_dir_, std::filesystem::path{memory_tag});
    ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(status, "In-memory external data reference tag");

    const Status wrapper_status =
        utils::ValidateExternalDataPath(base_dir_ / "model.onnx", std::filesystem::path{memory_tag});
    ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(wrapper_status, "In-memory external data reference tag");
  }
}

// Test cases for ValidateExternalDataPath.
TEST_F(PathValidationTest, ValidateExternalDataPath) {
  std::filesystem::path model_path = base_dir_ / "model.onnx";
  std::filesystem::path cwd = std::filesystem::current_path();
  const bool is_cwd_root = cwd == cwd.root_path();

  // Create empty external data files that we'll need for testing.
  CreateEmptyFile(base_dir_ / "data.bin");
  CreateDirectories(base_dir_ / "sub");
  CreateEmptyFile(base_dir_ / "sub" / "data.bin");
  CreateEmptyFile(cwd / "data.bin");
  CreateDirectories(cwd / "abc");
  CreateEmptyFile(cwd / "abc" / "data.bin");
  CreateEmptyFile(cwd / "data..bin");

  // Valid relative path.
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(model_path, "data.bin"));

  // Empty location not allowed.
  {
    Status status = utils::ValidateExternalDataPath(model_path, "");
    ASSERT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Empty external data path"));
  }

  // Path with ".." that escapes the base directory.
  ASSERT_FALSE(utils::ValidateExternalDataPath(model_path, "../data.bin").IsOK());

  // Absolute path.
  {
    Status status;
#ifdef _WIN32
    status = utils::ValidateExternalDataPath(model_path, "C:\\data.bin");
    ASSERT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Absolute path not allowed"));

    status = utils::ValidateExternalDataPath("", "C:\\data.bin");
    ASSERT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Absolute path not allowed"));
#endif  // Absolute path.

    // Paths starting from / should be rejected even on Windows.
    status = utils::ValidateExternalDataPath(model_path, "/data.bin");
    ASSERT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Absolute path not allowed"));

    status = utils::ValidateExternalDataPath("", "/data.bin");
    ASSERT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Absolute path not allowed"));
  }

  // Windows vs Unix path separators.
#ifdef _WIN32
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(model_path, "sub\\data.bin"));
#endif
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(model_path, "sub/data.bin"));

  // Model in a directory that does not exist.
  ASSERT_FALSE(utils::ValidateExternalDataPath("non_existent_dir/model.onnx", "data.bin").IsOK());

  // Model path is a bare filename (no directory component).
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath("model.onnx", "data.bin"));
  ASSERT_EQ(utils::ValidateExternalDataPath("model.onnx", "../data.bin").IsOK(), is_cwd_root);

  // Model relative path checks.
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath("./model.onnx", "data.bin"));
  ASSERT_EQ(utils::ValidateExternalDataPath("./model.onnx", "../data.bin").IsOK(), is_cwd_root);
#ifdef _WIN32
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(".\\model.onnx", "data.bin"));
  ASSERT_EQ(utils::ValidateExternalDataPath(".\\model.onnx", "../data.bin").IsOK(), is_cwd_root);
#endif

  ASSERT_STATUS_OK(utils::ValidateExternalDataPath("./abc/model.onnx", "data.bin"));
#ifdef _WIN32
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(".\\abc\\model.onnx", "data.bin"));
#endif

  //
  // Tests for an empty model path (model loaded from bytes).
  // The model path would be empty when 1) the session loads a model from bytes and 2) the application does not
  // set an external file folder path via the session config option
  // kOrtSessionOptionsModelExternalInitializersFileFolderPath.
  //

  // A simple filename is ok (would not escape current working directory).
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath("", "data.bin"));
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath("", "./data.bin"));

  // A ".." that is not a path component (part of the filename) is ok
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath("", "data..bin"));

  // A path that would escape the current working directory is invalid.
  ASSERT_EQ(utils::ValidateExternalDataPath("", "../data.bin").IsOK(), is_cwd_root);

  // A path that uses ".." but would not escape the current working directory should be fine.
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath("", "a/../data.bin"));

  // A path with multiple internal ".." that would escape current working direction should fail.
  ASSERT_EQ(utils::ValidateExternalDataPath("", "a/../../data.bin").IsOK(), is_cwd_root);
}

TEST_F(PathValidationTest, ValidateExternalDataPathWithSymlinkInside) {
  // Symbolic link that points inside the base directory.
  auto model_path = base_dir_ / "model.onnx";
  try {
    auto target = base_dir_ / "target.bin";
    std::ofstream{target};
    auto link = base_dir_ / "link.bin";
    std::filesystem::create_symlink(target, link);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping symlink tests since symlink creation is not supported in this environment. Exception: "
                 << e.what();
  }
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(model_path, "link.bin"));
}

TEST_F(PathValidationTest, ValidateExternalDataPathWithSymlinkOutside) {
  // Symbolic link that points outside the base directory.
  auto model_path = base_dir_ / "model.onnx";
  auto outside_target = outside_dir_ / "outside.bin";
  try {
    {
      std::ofstream{outside_target};
      auto outside_link = base_dir_ / "outside_link.bin";
      std::filesystem::create_symlink(outside_target, outside_link);
    }
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping symlink tests since symlink creation is not supported in this environment. Exception: " << e.what();
  }
  ASSERT_FALSE(utils::ValidateExternalDataPath(model_path, "outside_link.bin").IsOK());
}

TEST_F(PathValidationTest, ValidateExternalDataPathEmptyModelPathWithSymlinkInside) {
  // Test external data path validation when the model path is empty.
  // Specifically tests that the following scenario is valid:
  //   - A symbolic link within the current working directory pointing to a file still within CWD.
  try {
    std::filesystem::path cwd = std::filesystem::current_path();
    std::filesystem::path sub_dir = cwd / "symlink_test_subdir";
    CreateDirectories(sub_dir);

    std::filesystem::path target = sub_dir / "target_inside.bin";
    std::filesystem::path symlink = sub_dir / "link_inside.bin";
    std::ofstream{target};
    std::filesystem::create_symlink(target, symlink);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping test due to failure setting up directory and symlink files: "
                 << e.what();
  }

  EXPECT_STATUS_OK(utils::ValidateExternalDataPath("", "./symlink_test_subdir/link_inside.bin"));
}

TEST_F(PathValidationTest, ValidateExternalDataPathEmptyModelPathWithSymlinkOutside) {
  // Test external data path validation when the model path is empty.
  // Specifically tests that the following scenario is NOT valid:
  //  - A symbolic link within the current working directory pointing to a file outside CWD.
  try {
    std::filesystem::path cwd = std::filesystem::current_path();
    std::filesystem::path sub_dir = cwd / "symlink_test_subdir2";
    CreateDirectories(sub_dir);

    // Check if we can actually make a file outside of the current working directory (i.e., in a temp dir).
    // This is only possible if the current working directory is NOT the same as the temp directory.
    // Otherwise, we need to skip this test. This happens in Android CI.
    auto [cwd_end, outside_end] = std::mismatch(cwd.begin(), cwd.end(), outside_dir_.begin(), outside_dir_.end());
    if (cwd_end == cwd.end()) {
      GTEST_SKIP() << "Skipping test that needs to create a symlink outside of the cwd because the cwd is the same as "
                   << "the temp dir. cwd: " << cwd << " outside_dir_: " << outside_dir_;
    }

    std::filesystem::path outside_target = outside_dir_ / "outside_for_empty_basedir.bin";
    std::filesystem::path symlink = sub_dir / "outside_link.bin";
    std::ofstream{outside_target};
    std::filesystem::create_symlink(outside_target, symlink);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping test due to failure setting up directory and symlink files: "
                 << e.what();
  }

  Status status = utils::ValidateExternalDataPath("", "./symlink_test_subdir2/outside_link.bin");
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("escapes working directory"));
}

// Test that symlinked model + symlinked data in same blob store passes (HuggingFace layout).
// Layout:
//   base_dir_/blobs/model_blob       (real model file)
//   base_dir_/blobs/data_blob        (real data file)
//   base_dir_/snapshots/v1/model.onnx -> ../../blobs/model_blob  (symlink)
//   base_dir_/snapshots/v1/data.bin   -> ../../blobs/data_blob   (symlink)
TEST_F(PathValidationTest, ValidateExternalDataPathSymlinkedModelAndData_HuggingFaceLayout) {
  auto blobs_dir = base_dir_ / "blobs";
  auto snapshots_dir = base_dir_ / "snapshots" / "v1";
  try {
    CreateDirectories(blobs_dir);
    CreateDirectories(snapshots_dir);

    // Create real files in blobs/
    std::ofstream{blobs_dir / "model_blob"};
    std::ofstream{blobs_dir / "data_blob"};

    // Create symlinks in snapshots/v1/
    std::filesystem::create_symlink(blobs_dir / "model_blob", snapshots_dir / "model.onnx");
    std::filesystem::create_symlink(blobs_dir / "data_blob", snapshots_dir / "data.bin");
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping symlink test: " << e.what();
  }

  // model.onnx is a symlink; data.bin is also a symlink.
  // Both resolve to the same blobs/ directory — should pass.
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(snapshots_dir / "model.onnx", "data.bin"));
}

// Test that symlinked model + empty external data path is rejected (not silently accepted).
TEST_F(PathValidationTest, ValidateExternalDataPathSymlinkedModel_EmptyPathRejected) {
  auto blobs_dir = base_dir_ / "blobs";
  auto snapshots_dir = base_dir_ / "snapshots" / "v1";
  try {
    CreateDirectories(blobs_dir);
    CreateDirectories(snapshots_dir);
    std::ofstream{blobs_dir / "model_blob"};
    std::filesystem::create_symlink(blobs_dir / "model_blob", snapshots_dir / "model.onnx");
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping symlink test: " << e.what();
  }

  Status status = utils::ValidateExternalDataPath(snapshots_dir / "model.onnx", "");
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("Empty external data path"));
}

// Test that symlinked model + absolute external data path is rejected without symlink fallback.
TEST_F(PathValidationTest, ValidateExternalDataPathSymlinkedModel_AbsolutePathRejected) {
  auto blobs_dir = base_dir_ / "blobs";
  auto snapshots_dir = base_dir_ / "snapshots" / "v1";
  try {
    CreateDirectories(blobs_dir);
    CreateDirectories(snapshots_dir);
    std::ofstream{blobs_dir / "model_blob"};
    std::filesystem::create_symlink(blobs_dir / "model_blob", snapshots_dir / "model.onnx");
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping symlink test: " << e.what();
  }

  Status status = utils::ValidateExternalDataPath(snapshots_dir / "model.onnx", "/etc/passwd");
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("Absolute path not allowed"));
}

// Test that symlinked model + data symlink resolving OUTSIDE the real model dir is rejected.
TEST_F(PathValidationTest, ValidateExternalDataPathSymlinkedModel_DataEscapesRealDir) {
  auto blobs_dir = base_dir_ / "blobs";
  auto snapshots_dir = base_dir_ / "snapshots" / "v1";
  try {
    CreateDirectories(blobs_dir);
    CreateDirectories(snapshots_dir);
    std::ofstream{blobs_dir / "model_blob"};
    std::filesystem::create_symlink(blobs_dir / "model_blob", snapshots_dir / "model.onnx");

    // Create data symlink that resolves outside of blobs/ (the real model dir)
    auto outside_target = outside_dir_ / "evil.bin";
    std::ofstream{outside_target};
    std::filesystem::create_symlink(outside_target, snapshots_dir / "evil_data.bin");
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping symlink test: " << e.what();
  }

  Status status = utils::ValidateExternalDataPath(snapshots_dir / "model.onnx", "evil_data.bin");
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("escapes model directory"));
}

#if !defined(ORT_MINIMAL_BUILD)
// Hugging Face Hub cache layout of huggingface_hub >= 1.32, which stores Xet files in a blob store shared across
// the repos of a cache (https://huggingface.co/docs/huggingface_hub/guides/manage-cache):
//   hub/models--org--name/snapshots/rev/onnx/model.onnx       -> ../../../blobs/<model etag>
//   hub/models--org--name/snapshots/rev/onnx/model.onnx_data  -> ../../../blobs/<data etag>
//   hub/models--org--name/blobs/<model etag>                  -> ../../blobs/28/28aa...
//   hub/models--org--name/blobs/<data etag>                   -> ../../blobs/d4/d4bb...
//   hub/blobs/28/28aa...                                      (model)
//   hub/blobs/d4/d4bb...                                      (external data)
// The model and its external data resolve into different folders.
class HuggingFaceCachePathValidationTest : public PathValidationTest {
 protected:
  void SetUp() override {
    PathValidationTest::SetUp();
    hub_dir_ = base_dir_ / "hub";
    repo_dir_ = hub_dir_ / "models--org--name";
    model_dir_ = repo_dir_ / "snapshots" / "rev" / "onnx";
    model_path_ = model_dir_ / "model.onnx";
    try {
      std::filesystem::create_directories(model_dir_);
      std::filesystem::create_directories(repo_dir_ / "blobs");
      std::filesystem::create_directories(hub_dir_ / "blobs");
      WriteFile(hub_dir_ / "blobs" / ".huggingface-shared-blobs", "1");
      CreateSharedBlobFile(model_path_, model_hash_, "model");
      CreateSharedBlobFile(model_dir_ / "model.onnx_data", data_hash_, std::string(data_.begin(), data_.end()));
    } catch (const std::exception& e) {
      GTEST_SKIP() << "Skipping symlink test: " << e.what();
    }
  }

  static void WriteFile(const std::filesystem::path& path, const std::string& content) {
    std::ofstream{path, std::ios::binary} << content;
  }

  // huggingface_hub creates relative symlinks.
  static void CreateRelativeSymlink(const std::filesystem::path& target, const std::filesystem::path& link) {
    std::filesystem::create_symlink(target.lexically_relative(link.parent_path()), link);
  }

  // Creates `link` like huggingface_hub >= 1.32 does for a Xet file: a symlink to a repo blob, which is a symlink to
  // a file in the shared blob store named after the content hash.
  void CreateSharedBlobFile(const std::filesystem::path& link, const std::string& hash, const std::string& content) {
    const auto blob = hub_dir_ / "blobs" / hash.substr(0, 2) / hash;
    if (!std::filesystem::exists(blob)) {
      std::filesystem::create_directories(blob.parent_path());
      WriteFile(blob, content);
    }
    const auto repo_blob = repo_dir_ / "blobs" / ("etag_" + hash);
    if (!std::filesystem::is_symlink(repo_blob)) {
      CreateRelativeSymlink(blob, repo_blob);
    }
    CreateRelativeSymlink(repo_blob, link);
  }

  // Creates `link` as a symlink to a regular file in the repo's blobs/ folder.
  void CreateRepoBlobFile(const std::filesystem::path& link, const std::string& etag, const std::string& content) {
    const auto repo_blob = repo_dir_ / "blobs" / etag;
    WriteFile(repo_blob, content);
    CreateRelativeSymlink(repo_blob, link);
  }

  const std::string model_hash_ = "28" + std::string(62, 'a');
  const std::string data_hash_ = "d4" + std::string(62, 'b');
  const std::array<uint8_t, 4> data_{1, 2, 3, 4};
  std::filesystem::path hub_dir_;
  std::filesystem::path repo_dir_;
  std::filesystem::path model_dir_;
  std::filesystem::path model_path_;
};

TEST_F(HuggingFaceCachePathValidationTest, SharedBlobStore) {
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(model_path_, "model.onnx_data"));
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(model_path_, "./model.onnx_data"));
}

#if !defined(__wasm__)
// Loading the external data also validates the canonical path of the opened file.
TEST_F(HuggingFaceCachePathValidationTest, SharedBlobStoreLoadExternalData) {
  TensorProto tensor_proto;
  tensor_proto.set_name("weight");
  tensor_proto.set_data_type(TensorProto_DataType_UINT8);
  tensor_proto.add_dims(static_cast<int64_t>(data_.size()));
  ExternalDataInfo::SetExternalLocationToProto("model.onnx_data", 0, data_.size(), tensor_proto);

  OrtValue value;
  ASSERT_STATUS_OK(utils::GetExtDataFromTensorProto(Env::Default(), model_path_, tensor_proto, value));
  const auto loaded = value.Get<Tensor>().DataAsSpan<uint8_t>();
  EXPECT_EQ(std::vector<uint8_t>(loaded.begin(), loaded.end()), std::vector<uint8_t>(data_.begin(), data_.end()));
}
#endif

TEST_F(HuggingFaceCachePathValidationTest, RepoBlobModelWithSharedBlobData) {
  std::filesystem::remove(model_path_);
  CreateRepoBlobFile(model_path_, "model_etag", "model");
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(model_path_, "model.onnx_data"));
}

TEST_F(HuggingFaceCachePathValidationTest, SharedBlobModelWithRepoBlobData) {
  std::filesystem::remove(model_dir_ / "model.onnx_data");
  CreateRepoBlobFile(model_dir_ / "model.onnx_data", "data_etag", "data");
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(model_path_, "model.onnx_data"));
}

TEST_F(HuggingFaceCachePathValidationTest, ModelInSnapshotRootOrNestedSnapshotsFolder) {
  const auto snapshot_root = repo_dir_ / "snapshots" / "rev";
  for (const auto& dir : {snapshot_root,
                          model_dir_ / "snapshots" / "encoder",
                          snapshot_root / "export--v1" / "snapshots" / "encoder"}) {
    SCOPED_TRACE(ToUTF8String(dir.native()));
    std::filesystem::create_directories(dir);
    CreateSharedBlobFile(dir / "model.onnx", model_hash_, "model");
    CreateSharedBlobFile(dir / "model.onnx_data", data_hash_, "data");
    ASSERT_STATUS_OK(utils::ValidateExternalDataPath(dir / "model.onnx", "model.onnx_data"));
  }
  // External data in a real subdirectory under the model's snapshot directory should also pass.
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(snapshot_root / "model.onnx", "onnx/model.onnx_data"));
}

TEST_F(HuggingFaceCachePathValidationTest, NestedSnapshotForeignRepoBlobRejected) {
  const auto nested_dir =
      repo_dir_ / "snapshots" / "rev" / "export--v1" /
      "models--nested--repo" / "snapshots" / "encoder";
  std::filesystem::create_directories(nested_dir);
  CreateSharedBlobFile(nested_dir / "model.onnx", model_hash_, "model");

  const std::string foreign_hash = "28" + std::string(62, 'e');
  const auto foreign_blob = hub_dir_ / "blobs" / foreign_hash.substr(0, 2) / foreign_hash;
  std::filesystem::create_directories(foreign_blob.parent_path());
  WriteFile(foreign_blob, "FOREIGN-WEIGHTS");

  const auto nested_repo_dir =
      repo_dir_ / "snapshots" / "rev" / "export--v1" / "models--nested--repo";
  std::filesystem::create_directories(nested_repo_dir / "blobs");
  const auto foreign_repo_blob = nested_repo_dir / "blobs" / "foreign_etag";
  try {
    CreateRelativeSymlink(foreign_blob, foreign_repo_blob);
    CreateRelativeSymlink(foreign_repo_blob, nested_dir / "foreign.bin");
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping nested snapshot foreign blob test: " << e.what();
  }

  Status status = utils::ValidateExternalDataPath(nested_dir / "model.onnx", "foreign.bin");
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("escapes model directory"));
}

TEST_F(HuggingFaceCachePathValidationTest, DatasetsCacheRepoSupported) {
  const auto datasets_repo_dir = hub_dir_ / "datasets--org--name";
  std::filesystem::rename(repo_dir_, datasets_repo_dir);
  const auto model_path = datasets_repo_dir / model_path_.lexically_relative(repo_dir_);
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(model_path, "model.onnx_data"));
}

TEST_F(HuggingFaceCachePathValidationTest, ModelFolderLinkedFromOutsideCache) {
  const auto linked_model_dir = base_dir_ / "linked_model";
  try {
    std::filesystem::create_directory_symlink(model_dir_, linked_model_dir);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping directory symlink test: " << e.what();
  }
  ASSERT_STATUS_OK(utils::ValidateExternalDataPath(linked_model_dir / "model.onnx", "model.onnx_data"));
}

TEST_F(HuggingFaceCachePathValidationTest, ExternalDataOutsideModelDirectoryRejected) {
  // rev/data.bin resolves into the shared blob store as well, but its path leaves the model directory.
  CreateSharedBlobFile(model_dir_.parent_path() / "data.bin", "e5" + std::string(62, 'c'), "data");
  // Paths that climb out via ".." must be rejected even if they re-enter the model folder name ("onnx").
  for (const auto* external_data_path :
       {"../data.bin", "../onnx/model.onnx_data", "../../../snapshots/rev/onnx/model.onnx_data"}) {
    SCOPED_TRACE(external_data_path);
    Status status = utils::ValidateExternalDataPath(model_path_, external_data_path);
    ASSERT_FALSE(status.IsOK());
    EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("escapes model directory"));
  }
}

TEST_F(HuggingFaceCachePathValidationTest, SharedShardFileFromAnotherRepoRejected) {
  const std::string victim_hash = "28" + std::string(62, 'c');
  const auto victim_blob = hub_dir_ / "blobs" / victim_hash.substr(0, 2) / victim_hash;
  std::filesystem::create_directories(victim_blob.parent_path());
  WriteFile(victim_blob, "VICTIM-PRIVATE-WEIGHTS");

  const auto other_repo_dir = hub_dir_ / "models--other--repo";
  std::filesystem::create_directories(other_repo_dir / "blobs");
  const auto other_repo_blob = other_repo_dir / "blobs" / "other_repo_etag";
  CreateRelativeSymlink(victim_blob, other_repo_blob);

  // These leaf symlinks pass the snapshot containment and blob-store checks, but neither is bound to this
  // repository's own blobs/ entry.
  const auto direct_shared_link = model_dir_ / "direct_shared.bin";
  const auto other_repo_link = model_dir_ / "other_repo.bin";
  try {
    CreateRelativeSymlink(victim_blob, direct_shared_link);
    CreateRelativeSymlink(other_repo_blob, other_repo_link);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping cross-repository symlink test: " << e.what();
  }

  for (const auto* external_data_path : {"direct_shared.bin", "other_repo.bin"}) {
    SCOPED_TRACE(external_data_path);
    Status status = utils::ValidateExternalDataPath(model_path_, external_data_path);
    ASSERT_FALSE(status.IsOK());
    EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("escapes model directory"));
  }
}

TEST_F(HuggingFaceCachePathValidationTest, OutsideCacheFileSymlinkSharedShardRejected) {
  const std::string victim_hash = "28" + std::string(62, 'd');
  const auto victim_blob = hub_dir_ / "blobs" / victim_hash.substr(0, 2) / victim_hash;
  std::filesystem::create_directories(victim_blob.parent_path());
  WriteFile(victim_blob, "VICTIM-PRIVATE-WEIGHTS");

  const auto outside_model_dir = base_dir_ / "outside-model";
  std::filesystem::create_directories(outside_model_dir);
  const auto outside_model_path = outside_model_dir / "model.onnx";
  const auto outside_data_path = outside_model_dir / "victim.bin";
  try {
    CreateRelativeSymlink(hub_dir_ / "blobs" / model_hash_.substr(0, 2) / model_hash_,
                          outside_model_path);
    CreateRelativeSymlink(victim_blob, outside_data_path);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping outside-cache file symlink test: " << e.what();
  }

  Status status = utils::ValidateExternalDataPath(outside_model_path, "victim.bin");
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("escapes model directory"));
}

TEST_F(HuggingFaceCachePathValidationTest, DanglingModelSymlinkRejected) {
  std::filesystem::remove(model_path_);
  CreateRelativeSymlink(repo_dir_ / "blobs" / "missing_model_etag", model_path_);
  EXPECT_FALSE(utils::ValidateExternalDataPath(model_path_, "model.onnx_data").IsOK());
}

#if !defined(__wasm__)
namespace {
class OpenHookEnv final : public Env {
 public:
  OpenHookEnv(Env& base, std::function<void()> before_open, std::function<void()> after_open)
      : base_(base), before_open_(std::move(before_open)), after_open_(std::move(after_open)) {}

  EnvThread* CreateThread(const ORTCHAR_T* name_prefix, int index,
                          unsigned (*start_address)(int id, Eigen::ThreadPoolInterface* param),
                          Eigen::ThreadPoolInterface* threadpool, const ThreadOptions& thread_options) override {
    return base_.CreateThread(name_prefix, index, start_address, threadpool, thread_options);
  }
  int GetNumPhysicalCpuCores() const override { return base_.GetNumPhysicalCpuCores(); }
  std::vector<LogicalProcessors> GetDefaultThreadAffinities() const override {
    return base_.GetDefaultThreadAffinities();
  }
  int GetL2CacheSize() const override { return base_.GetL2CacheSize(); }
  void SleepForMicroseconds(int64_t micros) const override { base_.SleepForMicroseconds(micros); }
  common::Status GetFileLength(const ORTCHAR_T* file_path, size_t& length) const override {
    return base_.GetFileLength(file_path, length);
  }
  common::Status GetFileLength(int fd, size_t& file_size) const override {
    return base_.GetFileLength(fd, file_size);
  }
  common::Status ReadFileIntoBuffer(const ORTCHAR_T* file_path, FileOffsetType offset, size_t length,
                                    gsl::span<char> buffer) const override {
    return base_.ReadFileIntoBuffer(file_path, offset, length, buffer);
  }
  common::Status MapFileIntoMemory(const ORTCHAR_T* file_path, FileOffsetType offset, size_t length,
                                   MappedMemoryPtr& mapped_memory) const override {
    return base_.MapFileIntoMemory(file_path, offset, length, mapped_memory);
  }
#ifdef _WIN32
  bool FolderExists(const std::wstring& path) const override { return base_.FolderExists(path); }
  bool FileExists(const std::wstring& path) const override { return base_.FileExists(path); }
  common::Status CreateFolder(const std::wstring& path) const override { return base_.CreateFolder(path); }
  common::Status FileOpenRd(const std::wstring& path, int& fd) const override { return base_.FileOpenRd(path, fd); }
  common::Status FileOpenWr(const std::wstring& path, int& fd) const override { return base_.FileOpenWr(path, fd); }
#endif
  bool FolderExists(const std::string& path) const override { return base_.FolderExists(path); }
  bool FileExists(const std::string& path) const override { return base_.FileExists(path); }
  common::Status CreateFolder(const std::string& path) const override { return base_.CreateFolder(path); }
  common::Status DeleteFolder(const PathString& path) const override { return base_.DeleteFolder(path); }
  common::Status FileOpenRd(const std::string& path, int& fd) const override { return base_.FileOpenRd(path, fd); }
  common::Status FileOpenWr(const std::string& path, int& fd) const override { return base_.FileOpenWr(path, fd); }
  common::Status FileClose(int fd) const override { return base_.FileClose(fd); }
  common::Status GetCanonicalPath(const PathString& path, PathString& canonical_path) const override {
    return base_.GetCanonicalPath(path, canonical_path);
  }
  common::Status GetWeaklyCanonicalPath(const PathString& path, PathString& canonical_path) const override {
    return base_.GetWeaklyCanonicalPath(path, canonical_path);
  }
  PIDType GetSelfPid() const override { return base_.GetSelfPid(); }
  common::Status LoadDynamicLibrary(const PathString& library_filename, bool global_symbols,
                                    void** handle) const override {
    return base_.LoadDynamicLibrary(library_filename, global_symbols, handle);
  }
  common::Status UnloadDynamicLibrary(void* handle) const override { return base_.UnloadDynamicLibrary(handle); }
  PathString GetRuntimePath() const override { return base_.GetRuntimePath(); }
  common::Status GetSymbolFromLibrary(void* handle, const std::string& symbol_name, void** symbol) const override {
    return base_.GetSymbolFromLibrary(handle, symbol_name, symbol);
  }
  std::string FormatLibraryFileName(const std::string& name, const std::string& version) const override {
    return base_.FormatLibraryFileName(name, version);
  }
  const Telemetry& GetTelemetryProvider() const override { return base_.GetTelemetryProvider(); }
  std::string GetEnvironmentVar(const std::string& var_name) const override {
    return base_.GetEnvironmentVar(var_name);
  }
  common::Status OpenRandomAccessFile(const ORTCHAR_T* file_path,
                                      std::unique_ptr<RandomAccessFile>& file) const override {
    if (before_open_) {
      before_open_();
    }
    ORT_RETURN_IF_ERROR(base_.OpenRandomAccessFile(file_path, file));
    if (after_open_) {
      after_open_();
    }
    return common::Status::OK();
  }

 private:
  Env& base_;
  std::function<void()> before_open_;
  std::function<void()> after_open_;
};
}  // namespace

TEST_F(HuggingFaceCachePathValidationTest, OpenedFileDirectorySwapRejected) {
  // Simulate a TOCTOU swap on an untrusted directory outside the cache:
  //   1. `ValidateExternalDataPath` passes against `evil_dir` (regular files).
  //   2. Before `OpenRandomAccessFile`, `evil_dir/secret.bin` is swapped to another repo's shared blob.
  //   3. After `OpenRandomAccessFile` opens that blob, `evil_dir` is swapped to a directory symlink targeting
  //      `model_dir_` (a valid cache snapshot).
  // `ValidateOpenedExternalDataPath` must reject the opened blob because `model_dir_ / "secret.bin"` does not
  // resolve to it.
  const std::string other_hash = "f6" + std::string(62, 'd');
  const auto other_blob = hub_dir_ / "blobs" / other_hash.substr(0, 2) / other_hash;
  std::filesystem::create_directories(other_blob.parent_path());
  WriteFile(other_blob, "secret");

  // Verify directory symlinks are supported in this environment before running the swap test.
  const auto probe_dir_link = outside_dir_ / "probe_dir_link";
  try {
    std::filesystem::create_directory_symlink(model_dir_, probe_dir_link);
    std::filesystem::remove(probe_dir_link);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping directory symlink test: " << e.what();
  }

  const auto evil_dir = outside_dir_ / "evil_dir";
  std::filesystem::create_directories(evil_dir);
  WriteFile(evil_dir / "model.onnx", "evil_model");
  WriteFile(evil_dir / "secret.bin", "benign");

  OpenHookEnv hook_env(
      Env::Default(),
      [&]() {
        std::filesystem::remove(evil_dir / "secret.bin");
        std::filesystem::create_symlink(other_blob, evil_dir / "secret.bin");
      },
      [&]() {
        std::filesystem::remove_all(evil_dir);
        std::filesystem::create_directory_symlink(model_dir_, evil_dir);
      });

  TensorProto tensor_proto;
  tensor_proto.set_name("weight");
  tensor_proto.set_data_type(TensorProto_DataType_UINT8);
  tensor_proto.add_dims(6);
  ExternalDataInfo::SetExternalLocationToProto("secret.bin", 0, 6, tensor_proto);

  OrtValue value;
  Status status = utils::GetExtDataFromTensorProto(hook_env, evil_dir / "model.onnx", tensor_proto, value);
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("Opened external data file escapes model directory"));
}
#endif

TEST_F(HuggingFaceCachePathValidationTest, SymlinkedSubdirectoryEscapeRejected) {
  // Intermediate directory symlinks (including `symlink_dir/..`) must not allow reaching another repo's snapshot
  // or shared blob shard even when the final target resides in the shared blob store.
  const auto other_snapshot_dir = hub_dir_ / "models--other--repo" / "snapshots" / "main";
  const auto other_sub_dir = other_snapshot_dir / "sub";
  const std::string other_hash = "f6" + std::string(62, 'd');
  const auto other_blob = hub_dir_ / "blobs" / other_hash.substr(0, 2) / other_hash;
  std::filesystem::create_directories(other_sub_dir);
  std::filesystem::create_directories(other_blob.parent_path());
  WriteFile(other_blob, "secret");
  CreateRelativeSymlink(other_blob, other_snapshot_dir / "secret.bin");

  try {
    std::filesystem::create_directory_symlink(other_snapshot_dir, model_dir_ / "linked_repo");
    std::filesystem::create_directory_symlink(other_sub_dir, model_dir_ / "linked_sub");
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping directory symlink test: " << e.what();
  }

  for (const auto* external_data_path : {"linked_repo/secret.bin", "linked_sub/../secret.bin"}) {
    SCOPED_TRACE(external_data_path);
    Status status = utils::ValidateExternalDataPath(model_path_, external_data_path);
    ASSERT_FALSE(status.IsOK());
    EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("escapes model directory"));
  }
}

TEST_F(HuggingFaceCachePathValidationTest, BlobStoreOrShardDirectoryTargetRejected) {
  try {
    std::filesystem::create_directory_symlink(repo_dir_ / "blobs", model_dir_ / "repo_blobs_link");
    std::filesystem::create_directory_symlink(hub_dir_ / "blobs", model_dir_ / "shared_blobs_link");
    std::filesystem::create_directory_symlink(hub_dir_ / "blobs" / "d4", model_dir_ / "shard_dir_link");
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping directory symlink test: " << e.what();
  }

  for (const auto* external_data_path : {"repo_blobs_link", "shared_blobs_link", "shard_dir_link"}) {
    SCOPED_TRACE(external_data_path);
    EXPECT_FALSE(utils::ValidateExternalDataPath(model_path_, external_data_path).IsOK());
  }
}

TEST_F(HuggingFaceCachePathValidationTest, ExternalDataOutsideBlobStoresRejected) {
  WriteFile(repo_dir_ / "secret.bin", "secret");
  CreateRelativeSymlink(repo_dir_ / "secret.bin", model_dir_ / "in_cache.bin");
  WriteFile(outside_dir_ / "secret.bin", "secret");
  std::filesystem::create_symlink(outside_dir_ / "secret.bin", model_dir_ / "outside_cache.bin");

  for (const auto* external_data_path : {"in_cache.bin", "outside_cache.bin"}) {
    SCOPED_TRACE(external_data_path);
    Status status = utils::ValidateExternalDataPath(model_path_, external_data_path);
    ASSERT_FALSE(status.IsOK());
    EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("escapes model directory"));
  }
}

TEST_F(HuggingFaceCachePathValidationTest, ModelOutsideBlobStoresRejected) {
  WriteFile(outside_dir_ / "model.onnx", "model");
  std::filesystem::remove(model_path_);
  std::filesystem::create_symlink(outside_dir_ / "model.onnx", model_path_);
  EXPECT_FALSE(utils::ValidateExternalDataPath(model_path_, "model.onnx_data").IsOK());
}

TEST_F(HuggingFaceCachePathValidationTest, SymlinkedSharedBlobStoreRejected) {
  // A hub blobs/ symlink may point to a live marked shared store outside the cache.
  std::filesystem::rename(hub_dir_ / "blobs", outside_dir_ / "shared-store");
  WriteFile(outside_dir_ / "shared-store" / ".huggingface-shared-blobs", "1");

  const auto model_blob = outside_dir_ / "shared-store" / "28" / model_hash_;
  const auto data_blob = outside_dir_ / "shared-store" / "28" / data_hash_;
  std::filesystem::create_directories(model_blob.parent_path());
  WriteFile(model_blob, "model");
  WriteFile(data_blob, std::string(data_.begin(), data_.end()));

  try {
    std::filesystem::create_directory_symlink(outside_dir_ / "shared-store", hub_dir_ / "blobs");
    std::filesystem::remove(model_path_);
    std::filesystem::remove(model_dir_ / "model.onnx_data");
    CreateRelativeSymlink(model_blob, model_path_);
    CreateRelativeSymlink(data_blob, model_dir_ / "model.onnx_data");
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping directory symlink test: " << e.what();
  }

  ASSERT_TRUE(std::filesystem::is_regular_file(model_path_));
  ASSERT_TRUE(std::filesystem::is_regular_file(model_dir_ / "model.onnx_data"));
  EXPECT_FALSE(utils::ValidateExternalDataPath(model_path_, "model.onnx_data").IsOK());
}

TEST_F(HuggingFaceCachePathValidationTest, SymlinkedRepoBlobStoreRejected) {
  // A repository-local blobs/ directory must not be redirected to the shared store or another cache location.
  std::filesystem::remove_all(repo_dir_ / "blobs");
  try {
    std::filesystem::create_directory_symlink(hub_dir_ / "blobs" / "28", repo_dir_ / "blobs");
    std::filesystem::remove(model_path_);
    std::filesystem::remove(model_dir_ / "model.onnx_data");

    const std::string data_hash = "28" + std::string(62, 'f');
    const auto model_blob = hub_dir_ / "blobs" / "28" / model_hash_;
    const auto data_blob = hub_dir_ / "blobs" / "28" / data_hash;
    std::filesystem::create_directories(model_blob.parent_path());
    if (!std::filesystem::exists(model_blob)) {
      WriteFile(model_blob, "model");
    }
    WriteFile(data_blob, "data");

    CreateRelativeSymlink(repo_dir_ / "blobs" / model_hash_, model_path_);
    CreateRelativeSymlink(repo_dir_ / "blobs" / data_hash, model_dir_ / "model.onnx_data");
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping directory symlink test: " << e.what();
  }

  ASSERT_TRUE(std::filesystem::is_regular_file(model_path_));
  ASSERT_TRUE(std::filesystem::is_regular_file(model_dir_ / "model.onnx_data"));
  EXPECT_FALSE(utils::ValidateExternalDataPath(model_path_, "model.onnx_data").IsOK());
}

TEST_F(HuggingFaceCachePathValidationTest, OrdinaryBlobsV1SymlinksNotRejected) {
  std::filesystem::remove(hub_dir_ / "blobs" / ".huggingface-shared-blobs");

  const auto project_dir = base_dir_ / "project";
  const auto project_model_dir = project_dir / "blobs" / "v1";
  std::filesystem::create_directories(project_model_dir);
  WriteFile(project_model_dir / "model.onnx", "model");
  WriteFile(project_model_dir / "model.onnx_data", "data");

  const auto snapshot_dir = project_dir / "snapshots" / "rev";
  std::filesystem::create_directories(snapshot_dir);
  try {
    CreateRelativeSymlink(project_model_dir / "model.onnx", snapshot_dir / "model.onnx");
    CreateRelativeSymlink(project_model_dir / "model.onnx_data", snapshot_dir / "model.onnx_data");
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping ordinary blobs/v1 symlink test: " << e.what();
  }

  ASSERT_STATUS_OK(
      utils::ValidateExternalDataPath(snapshot_dir / "model.onnx", "model.onnx_data"));
}

TEST_F(HuggingFaceCachePathValidationTest, NotCacheRepoFolderRejected) {
  // A cached repo folder is named "<repo type>s--<repo id>".
  const auto other_repo_dir = hub_dir_ / "models";
  std::filesystem::rename(repo_dir_, other_repo_dir);
  const auto model_path = other_repo_dir / model_path_.lexically_relative(repo_dir_);
  EXPECT_FALSE(utils::ValidateExternalDataPath(model_path, "model.onnx_data").IsOK());
}
#endif  // !defined(ORT_MINIMAL_BUILD)

// Test that ValidateExternalDataPathFromDir rejects a non-existent file even if path is valid.
TEST_F(PathValidationTest, ValidateExternalDataPathFromDir_NonExistentFileRejected) {
  // base_dir_ exists but "no_such_file.bin" does not.
  Status status = utils::ValidateExternalDataPathFromDir(base_dir_, "no_such_file.bin");
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("does not exist"));
}

// Tests for ValidateExternalDataPathFromDir (directory-based overload used by EPs).
TEST_F(PathValidationTest, ValidateExternalDataPathFromDir_ValidSubpath) {
  // A valid relative path under the given directory should pass.
  CreateEmptyFile(base_dir_ / "engine.cache");
  CreateDirectories(base_dir_ / "subdir");
  CreateEmptyFile(base_dir_ / "subdir" / "engine.cache");

  ASSERT_STATUS_OK(utils::ValidateExternalDataPathFromDir(base_dir_, "engine.cache"));
  ASSERT_STATUS_OK(utils::ValidateExternalDataPathFromDir(base_dir_, "subdir/engine.cache"));
#ifdef _WIN32
  ASSERT_STATUS_OK(utils::ValidateExternalDataPathFromDir(base_dir_, "subdir\\engine.cache"));
#endif
}

TEST_F(PathValidationTest, ValidateExternalDataPathFromDir_EscapeViaDotDot) {
  // A path with ".." that escapes the directory must fail.
  CreateEmptyFile(outside_dir_ / "data.bin");

  Status status = utils::ValidateExternalDataPathFromDir(base_dir_, "../data.bin");
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("External data path escapes model directory"));
}

TEST_F(PathValidationTest, ValidateExternalDataPathFromDir_AbsolutePathRejected) {
  // Absolute paths must be rejected.
#ifdef _WIN32
  Status status = utils::ValidateExternalDataPathFromDir(base_dir_, "C:\\data.bin");
  ASSERT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Absolute path not allowed"));
#endif
  Status status_unix = utils::ValidateExternalDataPathFromDir(base_dir_, "/data.bin");
  ASSERT_THAT(status_unix.ErrorMessage(), ::testing::HasSubstr("Absolute path not allowed"));
}

TEST_F(PathValidationTest, ValidateExternalDataPathFromDir_EmptyPathRejected) {
  Status status = utils::ValidateExternalDataPathFromDir(base_dir_, "");
  ASSERT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Empty external data path"));
}

TEST_F(PathValidationTest, ValidateExternalDataPathFromDir_EmptyDirFallsToCwd) {
  // When directory is empty, should fall back to current working directory.
  std::filesystem::path cwd = std::filesystem::current_path();
  CreateEmptyFile(cwd / "fromdir_test_data.bin");
  other_files_.push_back(cwd / "fromdir_test_data.bin");

  ASSERT_STATUS_OK(utils::ValidateExternalDataPathFromDir("", "fromdir_test_data.bin"));
}

TEST_F(PathValidationTest, ValidateExternalDataPathFromDir_SymlinkOutsideRejected) {
  // A symlink that resolves outside the given directory must be rejected.
  auto outside_target = outside_dir_ / "outside_engine.bin";
  try {
    std::ofstream{outside_target};
    auto symlink_path = base_dir_ / "escape_link.bin";
    std::filesystem::create_symlink(outside_target, symlink_path);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Skipping symlink test: " << e.what();
  }

  Status status = utils::ValidateExternalDataPathFromDir(base_dir_, "escape_link.bin");
  ASSERT_FALSE(status.IsOK());
}

#if defined(_WIN32)
// Direct tests for the Windows AppContainer fallback used by
// WindowsEnv::GetWeaklyCanonicalPath. The AppContainer trigger itself can't be
// reproduced in a unit test environment; see microsoft/onnxruntime#28508.
TEST_F(PathValidationTest, WeaklyCanonicalPathNtVolumeFallback_ExistingDirectory) {
  std::filesystem::path canonical;
  ASSERT_TRUE(onnxruntime::internal::WeaklyCanonicalPathNtVolumeFallbackForTesting(base_dir_, canonical));

  EXPECT_THAT(canonical.wstring(), testing::StartsWith(L"\\\\?\\GLOBALROOT\\Device\\"));

  std::error_code ec;
  EXPECT_TRUE(std::filesystem::exists(canonical, ec)) << "ec=" << ec.message();
}

TEST_F(PathValidationTest, WeaklyCanonicalPathNtVolumeFallback_ExistingFile) {
  CreateEmptyFile(base_dir_ / "data.bin");

  std::filesystem::path canonical;
  ASSERT_TRUE(
      onnxruntime::internal::WeaklyCanonicalPathNtVolumeFallbackForTesting(base_dir_ / "data.bin", canonical));

  EXPECT_THAT(canonical.wstring(), testing::StartsWith(L"\\\\?\\GLOBALROOT\\Device\\"));

  std::error_code ec;
  EXPECT_TRUE(std::filesystem::exists(canonical, ec)) << "ec=" << ec.message();
  EXPECT_TRUE(std::filesystem::is_regular_file(canonical, ec)) << "ec=" << ec.message();
}

TEST_F(PathValidationTest, WeaklyCanonicalPathNtVolumeFallback_NonExistentLeafLexicallyAppended) {
  const std::filesystem::path leaf{L"does_not_exist.bin"};
  std::filesystem::path canonical;
  ASSERT_TRUE(onnxruntime::internal::WeaklyCanonicalPathNtVolumeFallbackForTesting(base_dir_ / leaf, canonical));

  EXPECT_THAT(canonical.wstring(), testing::StartsWith(L"\\\\?\\GLOBALROOT\\Device\\"));
  EXPECT_EQ(canonical.filename(), leaf);

  // The canonicalized parent must be a path-component prefix of the result so that the
  // containment check in ValidateExternalDataPath still works.
  std::filesystem::path parent_canonical;
  ASSERT_TRUE(onnxruntime::internal::WeaklyCanonicalPathNtVolumeFallbackForTesting(base_dir_, parent_canonical));
  auto [parent_end, full_it] = std::mismatch(parent_canonical.begin(), parent_canonical.end(),
                                             canonical.begin(), canonical.end());
  EXPECT_EQ(parent_end, parent_canonical.end())
      << "parent: " << parent_canonical << " full: " << canonical;
}

TEST_F(PathValidationTest, WeaklyCanonicalPathNtVolumeFallback_NonExistentMiddleAndLeaf) {
  std::filesystem::path canonical;
  ASSERT_TRUE(onnxruntime::internal::WeaklyCanonicalPathNtVolumeFallbackForTesting(
      base_dir_ / L"missing_dir" / L"data.bin", canonical));

  EXPECT_THAT(canonical.wstring(), testing::StartsWith(L"\\\\?\\GLOBALROOT\\Device\\"));
  EXPECT_EQ(canonical.filename(), std::filesystem::path{L"data.bin"});
  EXPECT_EQ(canonical.parent_path().filename(), std::filesystem::path{L"missing_dir"});
}

TEST_F(PathValidationTest, WeaklyCanonicalPathNtVolumeFallback_AllNonExistentReturnsFalse) {
  // Synthetic absolute path on a non-existent volume. The fallback must return false so
  // the caller surfaces the original weakly_canonical error rather than substituting an
  // unverified path.
  const std::filesystem::path bogus{L"\\\\?\\Volume{00000000-0000-0000-0000-000000000000}\\nope\\data.bin"};
  std::filesystem::path canonical;
  EXPECT_FALSE(onnxruntime::internal::WeaklyCanonicalPathNtVolumeFallbackForTesting(bogus, canonical));
}

TEST_F(PathValidationTest, WeaklyCanonicalPathNtVolumeFallback_MatchesWeaklyCanonicalAtFile) {
  // Compare via std::filesystem::equivalent: the fallback returns the NT form
  // (\\?\GLOBALROOT\Device\HarddiskVolumeN\...) while weakly_canonical returns the DOS
  // form (C:\...), but both must point at the same file.
  CreateEmptyFile(base_dir_ / "compare.bin");
  const auto target = base_dir_ / "compare.bin";

  std::error_code ec;
  const auto reference = std::filesystem::weakly_canonical(target, ec);
  ASSERT_FALSE(ec) << ec.message();

  std::filesystem::path fallback;
  ASSERT_TRUE(onnxruntime::internal::WeaklyCanonicalPathNtVolumeFallbackForTesting(target, fallback));

  EXPECT_TRUE(std::filesystem::equivalent(reference, fallback, ec))
      << "reference=" << reference << " fallback=" << fallback << " ec=" << ec.message();
}

TEST_F(PathValidationTest, WeaklyCanonicalPathNtVolumeFallback_ResolvesSymlinks) {
  const auto target = base_dir_ / "symlink_target.bin";
  const auto link = base_dir_ / "symlink_link.bin";
  try {
    std::ofstream{target};
    std::filesystem::create_symlink(target, link);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "Symlink creation not supported in this environment: " << e.what();
  }

  std::filesystem::path link_canonical;
  std::filesystem::path target_canonical;
  ASSERT_TRUE(onnxruntime::internal::WeaklyCanonicalPathNtVolumeFallbackForTesting(link, link_canonical));
  ASSERT_TRUE(onnxruntime::internal::WeaklyCanonicalPathNtVolumeFallbackForTesting(target, target_canonical));

  std::error_code ec;
  EXPECT_TRUE(std::filesystem::equivalent(link_canonical, target_canonical, ec))
      << "link=" << link_canonical << " target=" << target_canonical << " ec=" << ec.message();
}

TEST_F(PathValidationTest, WeaklyCanonicalPathNtVolumeFallback_ResolvesDotDot) {
  CreateDirectories(base_dir_ / "sub_for_dotdot");

  std::filesystem::path canonical;
  ASSERT_TRUE(onnxruntime::internal::WeaklyCanonicalPathNtVolumeFallbackForTesting(
      base_dir_ / "sub_for_dotdot" / "..", canonical));

  std::filesystem::path base_canonical;
  ASSERT_TRUE(onnxruntime::internal::WeaklyCanonicalPathNtVolumeFallbackForTesting(base_dir_, base_canonical));

  std::error_code ec;
  EXPECT_TRUE(std::filesystem::equivalent(canonical, base_canonical, ec))
      << "canonical=" << canonical << " base=" << base_canonical << " ec=" << ec.message();
}
#endif  // defined(_WIN32)

#if !defined(DISABLE_SPARSE_TENSORS)
// Regression test: SparseTensorProtoToDenseTensorProto must reject external_data paths
// that escape the model directory (path traversal via "../" in location).
TEST_F(PathValidationTest, SparseTensorExternalDataPathTraversalBlocked_Values) {
  // Create model directory and a "secret" file outside it.
  auto model_dir = base_dir_ / "model_dir";
  std::error_code ec;
  std::filesystem::create_directories(model_dir, ec);
  ASSERT_FALSE(ec) << "Failed to create model_dir: " << ec.message();

  // Write known float data to a file outside the model directory.
  auto secret_file = base_dir_ / "secret.bin";
  {
    std::ofstream ofs(secret_file, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "Failed to open " << secret_file;
    float secret_data[] = {42.0f, 99.0f};
    ofs.write(reinterpret_cast<const char*>(secret_data), sizeof(secret_data));
    ASSERT_TRUE(ofs.good()) << "Failed to write to " << secret_file;
  }

  // Construct a SparseTensorProto whose values use external data with a path-traversal location.
  ONNX_NAMESPACE::SparseTensorProto sparse;
  sparse.add_dims(4);  // dense shape: [4]

  // Values tensor: 2 non-zero float values stored in external file.
  auto* values = sparse.mutable_values();
  values->set_name("sparse_test");
  values->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  values->add_dims(2);  // 2 non-zero elements
  values->set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

  auto* loc = values->add_external_data();
  loc->set_key("location");
  loc->set_value("../secret.bin");  // path traversal!

  auto* len_entry = values->add_external_data();
  len_entry->set_key("length");
  len_entry->set_value(std::to_string(2 * sizeof(float)));

  // Indices: positions 0 and 1 in the dense tensor.
  auto* indices = sparse.mutable_indices();
  indices->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  indices->add_dims(2);
  indices->add_int64_data(0);
  indices->add_int64_data(1);

  // Attempt to convert — this should fail with a path validation error.
  ONNX_NAMESPACE::TensorProto dense;
  std::filesystem::path model_path = model_dir / "model.onnx";
  Status status = utils::SparseTensorProtoToDenseTensorProto(sparse, model_path, dense);
  ASSERT_FALSE(status.IsOK()) << "SparseTensorProtoToDenseTensorProto should reject path-traversal "
                                 "in values external_data location, but it succeeded (reading "
                                 "arbitrary file outside model directory).";
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("escapes"));
}

// Same as above but for path traversal in the indices external data.
TEST_F(PathValidationTest, SparseTensorExternalDataPathTraversalBlocked_Indices) {
  auto model_dir = base_dir_ / "model_dir";
  std::error_code ec;
  std::filesystem::create_directories(model_dir, ec);
  ASSERT_FALSE(ec) << "Failed to create model_dir: " << ec.message();

  // Write indices data (2 x int64) to a file outside the model directory.
  auto secret_file = base_dir_ / "indices_secret.bin";
  {
    std::ofstream ofs(secret_file, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "Failed to open " << secret_file;
    int64_t idx_data[] = {0, 1};
    ofs.write(reinterpret_cast<const char*>(idx_data), sizeof(idx_data));
    ASSERT_TRUE(ofs.good()) << "Failed to write to " << secret_file;
  }

  // Also need a valid values file inside the model directory.
  auto values_file = model_dir / "values.bin";
  {
    std::ofstream ofs(values_file, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "Failed to open " << values_file;
    float val_data[] = {1.0f, 2.0f};
    ofs.write(reinterpret_cast<const char*>(val_data), sizeof(val_data));
    ASSERT_TRUE(ofs.good()) << "Failed to write to " << values_file;
  }

  ONNX_NAMESPACE::SparseTensorProto sparse;
  sparse.add_dims(4);

  // Values: legitimate external data within model directory.
  auto* values = sparse.mutable_values();
  values->set_name("sparse_idx_test");
  values->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  values->add_dims(2);
  values->set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

  auto* val_loc = values->add_external_data();
  val_loc->set_key("location");
  val_loc->set_value("values.bin");

  auto* val_len = values->add_external_data();
  val_len->set_key("length");
  val_len->set_value(std::to_string(2 * sizeof(float)));

  // Indices: external data with path traversal.
  auto* indices = sparse.mutable_indices();
  indices->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  indices->add_dims(2);
  indices->set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

  auto* idx_loc = indices->add_external_data();
  idx_loc->set_key("location");
  idx_loc->set_value("../indices_secret.bin");  // path traversal!

  auto* idx_len = indices->add_external_data();
  idx_len->set_key("length");
  idx_len->set_value(std::to_string(2 * sizeof(int64_t)));

  ONNX_NAMESPACE::TensorProto dense;
  std::filesystem::path model_path = model_dir / "model.onnx";
  Status status = utils::SparseTensorProtoToDenseTensorProto(sparse, model_path, dense);
  ASSERT_FALSE(status.IsOK()) << "SparseTensorProtoToDenseTensorProto should reject path-traversal "
                                 "in indices external_data location, but it succeeded.";
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("escapes"));
}

// Regression test: SparseTensorProtoToDenseTensorProto must reject absolute paths
// in values external_data location.
TEST_F(PathValidationTest, SparseTensorExternalDataAbsolutePathBlocked_Values) {
  ONNX_NAMESPACE::SparseTensorProto sparse;
  sparse.add_dims(4);

  auto* values = sparse.mutable_values();
  values->set_name("abs_path_test");
  values->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  values->add_dims(2);
  values->set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

  auto* loc = values->add_external_data();
  loc->set_key("location");
  loc->set_value("/data.bin");  // absolute path

  auto* len_entry = values->add_external_data();
  len_entry->set_key("length");
  len_entry->set_value(std::to_string(2 * sizeof(float)));

  auto* indices = sparse.mutable_indices();
  indices->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  indices->add_dims(2);
  indices->add_int64_data(0);
  indices->add_int64_data(1);

  ONNX_NAMESPACE::TensorProto dense;
  std::filesystem::path model_path = base_dir_ / "model.onnx";
  Status status = utils::SparseTensorProtoToDenseTensorProto(sparse, model_path, dense);
  ASSERT_FALSE(status.IsOK()) << "SparseTensorProtoToDenseTensorProto should reject absolute path "
                                 "in values external_data location.";
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Absolute path not allowed"));

#ifdef _WIN32
  // Also verify Windows-style absolute path.
  loc->set_value("C:\\data.bin");
  status = utils::SparseTensorProtoToDenseTensorProto(sparse, model_path, dense);
  ASSERT_FALSE(status.IsOK()) << "SparseTensorProtoToDenseTensorProto should reject Windows absolute path "
                                 "in values external_data location.";
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Absolute path not allowed"));
#endif
}

// Regression test: SparseTensorProtoToDenseTensorProto must reject absolute paths
// in indices external_data location.
TEST_F(PathValidationTest, SparseTensorExternalDataAbsolutePathBlocked_Indices) {
  // Create a valid values file inside base_dir_ so values validation passes.
  auto values_file = base_dir_ / "values.bin";
  {
    std::ofstream ofs(values_file, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "Failed to open " << values_file;
    float val_data[] = {1.0f, 2.0f};
    ofs.write(reinterpret_cast<const char*>(val_data), sizeof(val_data));
    ASSERT_TRUE(ofs.good()) << "Failed to write to " << values_file;
  }

  ONNX_NAMESPACE::SparseTensorProto sparse;
  sparse.add_dims(4);

  // Values: legitimate external data within base_dir_.
  auto* values = sparse.mutable_values();
  values->set_name("abs_path_idx_test");
  values->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  values->add_dims(2);
  values->set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

  auto* val_loc = values->add_external_data();
  val_loc->set_key("location");
  val_loc->set_value("values.bin");

  auto* val_len = values->add_external_data();
  val_len->set_key("length");
  val_len->set_value(std::to_string(2 * sizeof(float)));

  // Indices: external data with absolute path.
  auto* indices = sparse.mutable_indices();
  indices->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  indices->add_dims(2);
  indices->set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

  auto* idx_loc = indices->add_external_data();
  idx_loc->set_key("location");
  idx_loc->set_value("/data.bin");  // absolute path

  auto* idx_len = indices->add_external_data();
  idx_len->set_key("length");
  idx_len->set_value(std::to_string(2 * sizeof(int64_t)));

  ONNX_NAMESPACE::TensorProto dense;
  std::filesystem::path model_path = base_dir_ / "model.onnx";
  Status status = utils::SparseTensorProtoToDenseTensorProto(sparse, model_path, dense);
  ASSERT_FALSE(status.IsOK()) << "SparseTensorProtoToDenseTensorProto should reject absolute path "
                                 "in indices external_data location.";
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Absolute path not allowed"));

#ifdef _WIN32
  idx_loc->set_value("C:\\data.bin");
  status = utils::SparseTensorProtoToDenseTensorProto(sparse, model_path, dense);
  ASSERT_FALSE(status.IsOK()) << "SparseTensorProtoToDenseTensorProto should reject Windows absolute path "
                                 "in indices external_data location.";
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Absolute path not allowed"));
#endif
}

// Regression test: validation must still reject escaping paths for zero-element dense tensors,
// which previously returned early before path validation ran.
TEST_F(PathValidationTest, SparseTensorExternalDataPathTraversalBlocked_ZeroDenseElements) {
  auto model_dir = base_dir_ / "model_dir";
  std::error_code ec;
  std::filesystem::create_directories(model_dir, ec);
  ASSERT_FALSE(ec) << "Failed to create model_dir: " << ec.message();

  // Create the escaping file so that a "file not found" error would NOT be raised.
  auto secret_file = base_dir_ / "secret.bin";
  {
    std::ofstream ofs(secret_file, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "Failed to open " << secret_file;
    ofs.put('\0');
    ASSERT_TRUE(ofs.good()) << "Failed to write to " << secret_file;
  }

  ONNX_NAMESPACE::SparseTensorProto sparse;
  sparse.add_dims(0);  // dense shape [0] → dense_elements == 0

  auto* values = sparse.mutable_values();
  values->set_name("zero_dense_test");
  values->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  values->add_dims(0);  // NNZ=0
  values->set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

  auto* loc = values->add_external_data();
  loc->set_key("location");
  loc->set_value("../secret.bin");  // path traversal

  auto* len_entry = values->add_external_data();
  len_entry->set_key("length");
  len_entry->set_value("0");

  auto* indices = sparse.mutable_indices();
  indices->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  indices->add_dims(0);

  ONNX_NAMESPACE::TensorProto dense;
  std::filesystem::path model_path = model_dir / "model.onnx";
  Status status = utils::SparseTensorProtoToDenseTensorProto(sparse, model_path, dense);
  ASSERT_FALSE(status.IsOK()) << "Should reject path-traversal in values even when dense_elements == 0.";
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("escapes"));
}

// Regression test: validation must reject escaping paths in indices even when NNZ == 0.
TEST_F(PathValidationTest, SparseTensorExternalDataPathTraversalBlocked_ZeroNNZ) {
  auto model_dir = base_dir_ / "model_dir";
  std::error_code ec;
  std::filesystem::create_directories(model_dir, ec);
  ASSERT_FALSE(ec) << "Failed to create model_dir: " << ec.message();

  // Create the escaping file so that a "file not found" error would NOT be raised.
  auto secret_file = base_dir_ / "indices_secret.bin";
  {
    std::ofstream ofs(secret_file, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "Failed to open " << secret_file;
    ofs.put('\0');
    ASSERT_TRUE(ofs.good()) << "Failed to write to " << secret_file;
  }

  ONNX_NAMESPACE::SparseTensorProto sparse;
  sparse.add_dims(4);  // dense shape [4] → non-zero dense_elements

  auto* values = sparse.mutable_values();
  values->set_name("zero_nnz_test");
  values->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  values->add_dims(0);  // NNZ=0

  auto* indices = sparse.mutable_indices();
  indices->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  indices->add_dims(0);
  indices->set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

  auto* idx_loc = indices->add_external_data();
  idx_loc->set_key("location");
  idx_loc->set_value("../indices_secret.bin");  // path traversal

  auto* idx_len = indices->add_external_data();
  idx_len->set_key("length");
  idx_len->set_value("0");

  ONNX_NAMESPACE::TensorProto dense;
  std::filesystem::path model_path = model_dir / "model.onnx";
  Status status = utils::SparseTensorProtoToDenseTensorProto(sparse, model_path, dense);
  ASSERT_FALSE(status.IsOK()) << "Should reject path-traversal in indices even when NNZ == 0.";
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("escapes"));
}

// Defense-in-depth: SparseTensorProtoToDenseTensorProto must reject ORT's in-memory address
// marker on sparse sub-tensors unconditionally. The trusted .ort loader is required to
// materialize sparse sub-tensors as inline raw_data so they never carry markers. Without this
// self-check, a caller that bypasses the Graph-ctor chokepoint would dereference an
// attacker-controlled address.
TEST(SparseTensorProtoToDenseTensorProtoMarkerTest, RejectsInMemoryMarkerOnValuesByDefault) {
  ONNX_NAMESPACE::SparseTensorProto sparse;
  sparse.add_dims(4);

  auto* values = sparse.mutable_values();
  values->set_name("sparse_marker_values");
  values->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  values->add_dims(2);
  values->set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);
  auto* loc = values->add_external_data();
  loc->set_key("location");
  loc->set_value(ToUTF8String(onnxruntime::utils::kTensorProtoLittleEndianMemoryAddressTag));
  auto* off = values->add_external_data();
  off->set_key("offset");
  off->set_value("0");
  auto* len = values->add_external_data();
  len->set_key("length");
  len->set_value(std::to_string(2 * sizeof(float)));

  auto* indices = sparse.mutable_indices();
  indices->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  indices->add_dims(2);
  indices->add_int64_data(0);
  indices->add_int64_data(1);

  ONNX_NAMESPACE::TensorProto dense;
  Status status = utils::SparseTensorProtoToDenseTensorProto(sparse, std::filesystem::path{}, dense);
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("in-memory address marker"));
}

TEST(SparseTensorProtoToDenseTensorProtoMarkerTest, RejectsInMemoryMarkerOnIndicesByDefault) {
  ONNX_NAMESPACE::SparseTensorProto sparse;
  sparse.add_dims(4);

  auto* values = sparse.mutable_values();
  values->set_name("sparse_marker_indices");
  values->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  values->add_dims(2);
  values->add_float_data(1.0f);
  values->add_float_data(2.0f);

  auto* indices = sparse.mutable_indices();
  indices->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  indices->add_dims(2);
  indices->set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);
  auto* loc = indices->add_external_data();
  loc->set_key("location");
  loc->set_value(ToUTF8String(onnxruntime::utils::kTensorProtoLittleEndianMemoryAddressTag));
  auto* off = indices->add_external_data();
  off->set_key("offset");
  off->set_value("0");
  auto* len = indices->add_external_data();
  len->set_key("length");
  len->set_value(std::to_string(2 * sizeof(int64_t)));

  ONNX_NAMESPACE::TensorProto dense;
  Status status = utils::SparseTensorProtoToDenseTensorProto(sparse, std::filesystem::path{}, dense);
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("in-memory address marker"));
}

#endif  // !defined(DISABLE_SPARSE_TENSORS)

// Defense-in-depth: ConstantNodeProtoToTensorProto must reject ORT's in-memory address marker
// on a Constant node's dense tensor attribute. This isolates the guard added in
// ConstantNodeProtoToTensorProto from the pre-existing dense-initializer guard in the Graph
// constructor: callers such as Graph::AddConstantProtoAsInitializer and the ORT-format build
// path emplace directly into name_to_initial_tensor_ and bypass that constructor-side check,
// so this test exercises the new chokepoint directly.
TEST(ConstantNodeProtoToTensorProtoMarkerTest, RejectsInMemoryMarkerOnDenseTensorAttribute) {
  ONNX_NAMESPACE::NodeProto node;
  node.set_op_type("Constant");
  node.set_name("malicious_constant");
  node.add_output("c");

  auto* attr = node.add_attribute();
  attr->set_name("value");
  attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_TENSOR);
  auto* t = attr->mutable_t();
  t->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  t->add_dims(4);
  t->set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

  // Backing buffer is irrelevant — the guard must reject before any dereference.
  static std::vector<uint8_t> backing(16, 0);

  auto* loc = t->add_external_data();
  loc->set_key("location");
  loc->set_value(ToUTF8String(onnxruntime::utils::kTensorProtoLittleEndianMemoryAddressTag));
  auto* off = t->add_external_data();
  off->set_key("offset");
  off->set_value(std::to_string(reinterpret_cast<intptr_t>(backing.data())));
  auto* len = t->add_external_data();
  len->set_key("length");
  len->set_value(std::to_string(backing.size()));

  ONNX_NAMESPACE::TensorProto tensor_out;
  Status status = utils::ConstantNodeProtoToTensorProto(node, std::filesystem::path{}, tensor_out);
  ASSERT_FALSE(status.IsOK())
      << "Constant node tensor attribute with an in-memory address marker must be rejected.";
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("in-memory address marker"));
}

// A Constant node reaches this helper from model-local function bodies and subgraphs, where the
// output list and the attribute set are model controlled and need not match the op schema.
TEST(ConstantNodeProtoToTensorProtoTest, RejectsUnexpectedOutputCountAndAttributeType) {
  // No output: the tensor name is derived from output(0), which must not be indexed blindly.
  {
    ONNX_NAMESPACE::NodeProto node;
    node.set_op_type("Constant");
    node.set_name("no_output_constant");

    auto* attr = node.add_attribute();
    attr->set_name("value_int");
    attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
    attr->set_i(1);

    ONNX_NAMESPACE::TensorProto tensor_out;
    Status status = utils::ConstantNodeProtoToTensorProto(node, std::filesystem::path{}, tensor_out);
    ASSERT_FALSE(status.IsOK());
    EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("should have 1 output"));
  }

  // More than one output.
  {
    ONNX_NAMESPACE::NodeProto node;
    node.set_op_type("Constant");
    node.set_name("two_output_constant");
    node.add_output("c0");
    node.add_output("c1");

    auto* attr = node.add_attribute();
    attr->set_name("value_int");
    attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
    attr->set_i(1);

    ONNX_NAMESPACE::TensorProto tensor_out;
    Status status = utils::ConstantNodeProtoToTensorProto(node, std::filesystem::path{}, tensor_out);
    ASSERT_FALSE(status.IsOK());
    EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("should have 1 output"));
  }

  // No attributes at all.
  {
    ONNX_NAMESPACE::NodeProto node;
    node.set_op_type("Constant");
    node.set_name("no_attribute_constant");
    node.add_output("c");

    ONNX_NAMESPACE::TensorProto tensor_out;
    Status status = utils::ConstantNodeProtoToTensorProto(node, std::filesystem::path{}, tensor_out);
    ASSERT_FALSE(status.IsOK());
    EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("has no data attributes"));
  }

  // An attribute whose type carries no value must produce a Status, not an exception, so that
  // builds without exception support reject the model instead of terminating.
  {
    ONNX_NAMESPACE::NodeProto node;
    node.set_op_type("Constant");
    node.set_name("undefined_attribute_constant");
    node.add_output("c");

    auto* attr = node.add_attribute();
    attr->set_name("value");
    attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_UNDEFINED);

    ONNX_NAMESPACE::TensorProto tensor_out;
    Status status = utils::ConstantNodeProtoToTensorProto(node, std::filesystem::path{}, tensor_out);
    ASSERT_FALSE(status.IsOK());
    EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Unsupported attribute value type"));
  }
}

// Defense-in-depth: GetExtDataFromTensorProto must reject absolute external paths even when
// called with an empty model_path (e.g. from training checkpoint or custom-op init paths).
// Previously, ValidateExternalDataPath was only invoked from Graph::ConvertInitializersIntoOrtValues,
// so direct callers of GetExtDataFromTensorProto could load arbitrary files.
TEST(GetExtDataFromTensorProtoTest, RejectsAbsoluteExternalPathWithEmptyModelPath) {
  ONNX_NAMESPACE::TensorProto tensor_proto;
  tensor_proto.set_name("abs_external");
  tensor_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(2);
  tensor_proto.set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

  auto* loc = tensor_proto.add_external_data();
  loc->set_key("location");
#ifdef _WIN32
  loc->set_value("C:\\data.bin");
#else
  loc->set_value("/etc/passwd");
#endif

  auto* off = tensor_proto.add_external_data();
  off->set_key("offset");
  off->set_value("0");

  auto* len = tensor_proto.add_external_data();
  len->set_key("length");
  len->set_value(std::to_string(2 * sizeof(float)));

  OrtValue value;
  Status status = utils::GetExtDataFromTensorProto(Env::Default(), {}, tensor_proto, value);
  ASSERT_FALSE(status.IsOK()) << "Absolute external path must be rejected even with empty model_path.";
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Absolute path not allowed"));
}

// Defense-in-depth: GetExtDataFromTensorProto must reject directory-escaping external paths even
// when the caller passes a non-empty model_path. This guards callers outside Graph::Resolve.
TEST(GetExtDataFromTensorProtoTest, RejectsEscapingExternalPath) {
  ONNX_NAMESPACE::TensorProto tensor_proto;
  tensor_proto.set_name("escape_external");
  tensor_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(2);
  tensor_proto.set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

  auto* loc = tensor_proto.add_external_data();
  loc->set_key("location");
  loc->set_value("../escape.bin");

  auto* off = tensor_proto.add_external_data();
  off->set_key("offset");
  off->set_value("0");

  auto* len = tensor_proto.add_external_data();
  len->set_key("length");
  len->set_value(std::to_string(2 * sizeof(float)));

  OrtValue value;
  // Pass a synthetic model_path so the validator has a model directory to compare against.
  std::filesystem::path model_path = std::filesystem::temp_directory_path() / "sub" / "model.onnx";
  Status status = utils::GetExtDataFromTensorProto(Env::Default(), model_path, tensor_proto, value);
  ASSERT_FALSE(status.IsOK()) << "Directory-escaping external path must be rejected.";
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("escapes"));
}

TEST(TensorProtoUtilsTest, GetNodeProtoLayeringAnnotation) {
  // Case 1: Annotation exists
  {
    ONNX_NAMESPACE::NodeProto node_proto;
    node_proto.set_name("test_node");
    auto* prop = node_proto.add_metadata_props();
    prop->set_key(utils::kNodeProtoLayerAnnotation);
    prop->set_value("foo");

    auto result = utils::GetNodeProtoLayeringAnnotation(node_proto);
    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(result.value(), "foo");
  }

  // Case 2: Annotation missing (empty metadata_props)
  {
    ONNX_NAMESPACE::NodeProto node_proto;
    node_proto.set_name("test_node");

    auto result = utils::GetNodeProtoLayeringAnnotation(node_proto);
    EXPECT_FALSE(result.has_value());
  }

  // Case 3: Other metadata exists, but not the annotation
  {
    ONNX_NAMESPACE::NodeProto node_proto;
    node_proto.set_name("test_node");
    auto* prop = node_proto.add_metadata_props();
    prop->set_key("some_other_key");
    prop->set_value("some_value");

    auto result = utils::GetNodeProtoLayeringAnnotation(node_proto);
    EXPECT_FALSE(result.has_value());
  }

  // Case 4: Multiple metadata, including the annotation
  {
    ONNX_NAMESPACE::NodeProto node_proto;
    node_proto.set_name("test_node");

    auto* prop1 = node_proto.add_metadata_props();
    prop1->set_key("some_other_key");
    prop1->set_value("some_value");

    auto* prop2 = node_proto.add_metadata_props();
    prop2->set_key(utils::kNodeProtoLayerAnnotation);
    prop2->set_value("bar");

    auto* prop3 = node_proto.add_metadata_props();
    prop3->set_key("yet_another_key");
    prop3->set_value("baz");

    auto result = utils::GetNodeProtoLayeringAnnotation(node_proto);
    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(result.value(), "bar");
  }
}

// Tests for ValidateEmbeddedTensorProtoDataSizeAndShape and embedded initializer size limits

TEST(TensorProtoDataSizeShapeValidationTest, ValidTensorProtoWithRawData) {
  // A valid float tensor with 4 elements and matching raw_data
  TensorProto tensor_proto;
  tensor_proto.set_name("valid_raw");
  tensor_proto.set_data_type(TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(2);
  tensor_proto.add_dims(2);
  // 4 floats = 16 bytes
  std::string raw(16, '\0');
  tensor_proto.set_raw_data(raw);

  ASSERT_STATUS_OK(utils::ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto));
}

TEST(TensorProtoDataSizeShapeValidationTest, ValidTensorProtoWithTypedData) {
  // A valid float tensor with typed float_data
  TensorProto tensor_proto;
  tensor_proto.set_name("valid_typed");
  tensor_proto.set_data_type(TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(3);
  tensor_proto.add_float_data(1.0f);
  tensor_proto.add_float_data(2.0f);
  tensor_proto.add_float_data(3.0f);

  ASSERT_STATUS_OK(utils::ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto));
}

TEST(TensorProtoDataSizeShapeValidationTest, ValidZeroElementTensor) {
  // A valid zero-element tensor (one dim is 0)
  TensorProto tensor_proto;
  tensor_proto.set_name("zero_elem");
  tensor_proto.set_data_type(TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(0);
  tensor_proto.add_dims(5);

  ASSERT_STATUS_OK(utils::ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto));
}

TEST(TensorProtoDataSizeShapeValidationTest, LargeDimsNoDataRejected) {
  // Malicious: large dims but no data at all
  TensorProto tensor_proto;
  tensor_proto.set_name("malicious_no_data");
  tensor_proto.set_data_type(TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(10000);
  tensor_proto.add_dims(10000);
  // No raw_data or float_data set

  auto status = utils::ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto);
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("does not match expected count from shape"));
}

TEST(TensorProtoDataSizeShapeValidationTest, LargeDimsSmallRawDataRejected) {
  // Malicious: large dims with tiny raw_data
  TensorProto tensor_proto;
  tensor_proto.set_name("malicious_small_raw");
  tensor_proto.set_data_type(TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(10000);
  tensor_proto.add_dims(10000);
  // Only 4 bytes of raw data (1 float), but shape says 100M elements
  std::string raw(4, '\0');
  tensor_proto.set_raw_data(raw);

  auto status = utils::ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto);
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("does not match expected size from shape and data type"));
}

TEST(TensorProtoDataSizeShapeValidationTest, LargeDimsSmallTypedDataRejected) {
  // Malicious: large dims with just a few typed data elements
  TensorProto tensor_proto;
  tensor_proto.set_name("malicious_small_typed");
  tensor_proto.set_data_type(TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(10000);
  tensor_proto.add_dims(10000);
  tensor_proto.add_float_data(1.0f);

  auto status = utils::ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto);
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("does not match expected count from shape"));
}

TEST(TensorProtoDataSizeShapeValidationTest, EmbeddedInitializerExceeding2GiBRejected) {
  // A tensor whose declared shape exceeds 2 GiB should be rejected by TensorProtoToOrtValue and
  // CreateTensorFromTensorProto.
  TensorProto tensor_proto;
  tensor_proto.set_name("too_large");
  tensor_proto.set_data_type(TensorProto_DataType_FLOAT);
  // 536870913 floats * 4 bytes = 2147483652 bytes > 2 GiB
  tensor_proto.add_dims(536870913);
  // No data — the 2 GiB check should trigger before the consistency check

  // Test call to TensorProtoToOrtValue
  {
    OrtValue ort_value;
    auto status = utils::TensorProtoToOrtValue(Env::Default(), std::filesystem::path{},
                                               tensor_proto, CPUAllocator::DefaultInstance(), ort_value);
    ASSERT_FALSE(status.IsOK());
    EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("exceeds the 2147483648 byte limit"));
  }

  // Test call to CreateTensorFromTensorProto
  {
    Tensor tensor;
    auto status = utils::CreateTensorFromTensorProto(Env::Default(), std::filesystem::path{},
                                                     tensor_proto, tensor);
    ASSERT_FALSE(status.IsOK());
    EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("exceeds the 2147483648 byte limit"));
  }
}

TEST(TensorProtoDataSizeShapeValidationTest, ValidStringTensorProto) {
  // A valid string tensor with matching string_data
  TensorProto tensor_proto;
  tensor_proto.set_name("valid_string");
  tensor_proto.set_data_type(TensorProto_DataType_STRING);
  tensor_proto.add_dims(2);
  tensor_proto.add_string_data("hello");
  tensor_proto.add_string_data("world");

  ASSERT_STATUS_OK(utils::ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto));
}

TEST(TensorProtoDataSizeShapeValidationTest, StringTensorWithMismatchedCountRejected) {
  TensorProto tensor_proto;
  tensor_proto.set_name("bad_string");
  tensor_proto.set_data_type(TensorProto_DataType_STRING);
  tensor_proto.add_dims(100);
  tensor_proto.add_string_data("only_one");

  auto status = utils::ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto);
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("does not match expected count from shape"));
}

TEST(TensorProtoDataSizeShapeValidationTest, NegativeDimsRejected) {
  TensorProto tensor_proto;
  tensor_proto.set_name("negative_dims");
  tensor_proto.set_data_type(TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(-1);
  tensor_proto.add_dims(10);

  auto status = utils::ValidateEmbeddedTensorProtoDataSizeAndShape(tensor_proto);
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("negative dimensions"));
}

#if !defined(__wasm__)
// Tests for external data file size validation in ReadExternalDataForTensor.
// These verify that the file size is checked before allocating memory for the tensor.

TEST(TensorProtoDataSizeShapeValidationTest, ExternalDataFileTooSmallForDeclaredShape) {
  // Create a small external data file with 4 floats (16 bytes)
  std::basic_string<ORTCHAR_T> filename(ORT_TSTR("ext_small_XXXXXX"));
  FILE* fp;
  CreateTestFile(fp, filename);
  const float small_data[] = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_EQ(sizeof(small_data), fwrite(small_data, 1, sizeof(small_data), fp));
  ASSERT_EQ(0, fclose(fp));
  std::unique_ptr<ORTCHAR_T, decltype(&DeleteFileFromDisk)> file_deleter(
      const_cast<ORTCHAR_T*>(filename.c_str()), DeleteFileFromDisk);

  // Declare a tensor with 1000 floats (4000 bytes) but the file only has 16 bytes
  TensorProto tensor_proto;
  tensor_proto.set_name("malicious_external");
  tensor_proto.set_data_type(TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(1000);
  tensor_proto.set_data_location(TensorProto_DataLocation_EXTERNAL);
  auto* location = tensor_proto.add_external_data();
  location->set_key("location");
  location->set_value(ToUTF8String(filename));

  std::vector<uint8_t> unpacked_tensor;
  auto status = utils::UnpackInitializerData(tensor_proto, std::filesystem::path{}, unpacked_tensor);
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("out of bounds"));
}

TEST(TensorProtoDataSizeShapeValidationTest, ExternalDataOffsetPushesReadPastEndOfFile) {
  // Create an external data file with 4 floats (16 bytes)
  std::basic_string<ORTCHAR_T> filename(ORT_TSTR("ext_offset_XXXXXX"));
  FILE* fp;
  CreateTestFile(fp, filename);
  const float data[] = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_EQ(sizeof(data), fwrite(data, 1, sizeof(data), fp));
  ASSERT_EQ(0, fclose(fp));
  std::unique_ptr<ORTCHAR_T, decltype(&DeleteFileFromDisk)> file_deleter(
      const_cast<ORTCHAR_T*>(filename.c_str()), DeleteFileFromDisk);

  // Declare a tensor with 4 floats (16 bytes) but at offset 8, so read needs bytes [8..24) but file is only 16 bytes
  TensorProto tensor_proto;
  tensor_proto.set_name("offset_external");
  tensor_proto.set_data_type(TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(4);
  tensor_proto.set_data_location(TensorProto_DataLocation_EXTERNAL);
  auto* location = tensor_proto.add_external_data();
  location->set_key("location");
  location->set_value(ToUTF8String(filename));
  auto* offset = tensor_proto.add_external_data();
  offset->set_key("offset");
  offset->set_value("8");

  std::vector<uint8_t> unpacked_tensor;
  auto status = utils::UnpackInitializerData(tensor_proto, std::filesystem::path{}, unpacked_tensor);
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("out of bounds"));
}

TEST(TensorProtoDataSizeShapeValidationTest, ExternalDataValidFileSizeSucceeds) {
  // Create an external data file with exactly 4 floats (16 bytes)
  std::basic_string<ORTCHAR_T> filename(ORT_TSTR("ext_valid_XXXXXX"));
  FILE* fp;
  CreateTestFile(fp, filename);
  const float data[] = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_EQ(sizeof(data), fwrite(data, 1, sizeof(data), fp));
  ASSERT_EQ(0, fclose(fp));
  std::unique_ptr<ORTCHAR_T, decltype(&DeleteFileFromDisk)> file_deleter(
      const_cast<ORTCHAR_T*>(filename.c_str()), DeleteFileFromDisk);

  // Declare a tensor with matching shape (4 floats = 16 bytes)
  TensorProto tensor_proto;
  tensor_proto.set_name("valid_external");
  tensor_proto.set_data_type(TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(4);
  tensor_proto.set_data_location(TensorProto_DataLocation_EXTERNAL);
  auto* location = tensor_proto.add_external_data();
  location->set_key("location");
  location->set_value(ToUTF8String(filename));

  std::vector<uint8_t> unpacked_tensor;
  ASSERT_STATUS_OK(utils::UnpackInitializerData(tensor_proto, std::filesystem::path{}, unpacked_tensor));
  ASSERT_EQ(unpacked_tensor.size(), sizeof(data));
}

TEST(TensorProtoDataSizeShapeValidationTest, UnpackInitializerDataRejectsInlineRawDataShapeMismatch) {
  TensorProto tensor_proto;
  tensor_proto.set_name("inline_raw_mismatch");
  tensor_proto.set_data_type(TensorProto_DataType_FLOAT);
  tensor_proto.add_dims(2);

  const float raw_value = 1.0f;
  utils::SetRawDataInTensorProto(tensor_proto, &raw_value, sizeof(raw_value));

  std::vector<uint8_t> unpacked_tensor;
  auto status = utils::UnpackInitializerData(tensor_proto, std::filesystem::path{}, unpacked_tensor);
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("raw_data size"));
}

#if defined(ENABLE_D3D12_FILE_LOADING) && !defined(ORT_MINIMAL_BUILD)
TEST(TensorProtoDataSizeShapeValidationTest, RegisterExternalDataLoadCandidateCachesValidatedPath) {
  class RecordingExternalDataLoader final : public IExternalDataLoader {
   public:
    struct Candidate {
      std::filesystem::path path;
      std::string name;
      FileOffsetType offset = 0;
      size_t length = 0;
    };

    bool CanLoad(const OrtMemoryInfo&) const override { return true; }

    common::Status RegisterLoadCandidate(const Env&,
                                         const std::filesystem::path& data_file_path,
                                         std::string_view tensor_name,
                                         FileOffsetType data_offset,
                                         SafeInt<size_t> data_length) const override {
      candidates.push_back(Candidate{data_file_path, std::string(tensor_name), data_offset,
                                     static_cast<size_t>(data_length)});
      return common::Status::OK();
    }

    mutable std::vector<Candidate> candidates;
  };

  TemporaryDirectory temp_dir(ORT_TSTR("ext_candidate_cache_test"));
  const std::filesystem::path temp_dir_path(temp_dir.Path());
  const auto data_file_path = temp_dir_path / ORT_TSTR("weights.bin");
  const auto model_path = temp_dir_path / ORT_TSTR("model.onnx");
  {
    std::ofstream out(data_file_path, std::ios::binary);
    const std::array<float, 8> payload{};
    out.write(reinterpret_cast<const char*>(payload.data()), sizeof(payload));
  }

  auto make_tensor = [](const char* name, const char* location, int64_t offset, int64_t length) {
    TensorProto tp;
    tp.set_name(name);
    tp.set_data_type(TensorProto_DataType_FLOAT);
    tp.add_dims(4);
    tp.set_data_location(TensorProto_DataLocation_EXTERNAL);
    auto* loc = tp.add_external_data();
    loc->set_key("location");
    loc->set_value(location);
    auto* off = tp.add_external_data();
    off->set_key("offset");
    off->set_value(std::to_string(offset));
    auto* len = tp.add_external_data();
    len->set_key("length");
    len->set_value(std::to_string(length));
    return tp;
  };

  RecordingExternalDataLoader loader;
  ExternalDataFileCache file_cache;

  const TensorProto t0 = make_tensor("w0", "weights.bin", 0, 16);
  const TensorProto t1 = make_tensor("w1", "weights.bin", 16, 16);
  ASSERT_STATUS_OK(utils::RegisterExternalDataLoadCandidateFromTensorProto(
      Env::Default(), model_path, t0, loader, &file_cache));
  EXPECT_TRUE(file_cache.model_dir_initialized);
  EXPECT_EQ(file_cache.validated_rel_paths.size(), 1u);
  EXPECT_EQ(file_cache.validated_rel_paths.count(ORT_TSTR("weights.bin")), 1u);

  ASSERT_STATUS_OK(utils::RegisterExternalDataLoadCandidateFromTensorProto(
      Env::Default(), model_path, t1, loader, &file_cache));
  EXPECT_EQ(file_cache.validated_rel_paths.size(), 1u);
  ASSERT_EQ(loader.candidates.size(), 2u);
  EXPECT_EQ(loader.candidates[0].name, "w0");
  EXPECT_EQ(loader.candidates[0].offset, 0);
  EXPECT_EQ(loader.candidates[0].length, 16u);
  EXPECT_EQ(loader.candidates[0].path, data_file_path);
  EXPECT_EQ(loader.candidates[1].name, "w1");
  EXPECT_EQ(loader.candidates[1].offset, 16);
  EXPECT_EQ(loader.candidates[1].length, 16u);
  EXPECT_EQ(loader.candidates[1].path, data_file_path);

  // Path traversal outside model directory must still be rejected and not cached.
  const TensorProto bad = make_tensor("bad", "../escape.bin", 0, 16);
  ASSERT_FALSE(utils::RegisterExternalDataLoadCandidateFromTensorProto(
                   Env::Default(), model_path, bad, loader, &file_cache)
                   .IsOK());
  EXPECT_EQ(file_cache.validated_rel_paths.size(), 1u);
  EXPECT_EQ(loader.candidates.size(), 2u);
}
#endif  // defined(ENABLE_D3D12_FILE_LOADING) && !defined(ORT_MINIMAL_BUILD)
#endif  // !defined(__wasm__)

#if !defined(ORT_MINIMAL_BUILD) && !defined(__wasm__)
// Positive control: valid matching external tensor copy succeeds.
TEST(TensorProtoUtilsTest, ExternalTensorCopyPreservesMatchingDestination) {
  std::basic_string<ORTCHAR_T> filename(ORT_TSTR("matching_tensor_XXXXXX"));
  const std::vector<float> expected{1.0f, 0.0f, -2.0f, 3.0f};
  TensorProto proto;
  CreateTensorWithExternalData<float>(TensorProto_DataType_FLOAT, expected, filename, proto);
  std::unique_ptr<ORTCHAR_T, decltype(&DeleteFileFromDisk)> file_deleter(
      const_cast<ORTCHAR_T*>(filename.c_str()), DeleteFileFromDisk);
  Tensor destination(DataTypeImpl::GetType<float>(), TensorShape({4}), CPUAllocator::DefaultInstance());
  ASSERT_STATUS_OK(utils::TensorProtoToTensor(Env::Default(), {}, proto, destination));
  EXPECT_THAT(gsl::make_span(destination.Data<float>(), expected.size()),
              ::testing::ElementsAreArray(expected));
}

// UINT8 and UINT4 both report an element size of 1 and the shapes match, so only the byte-capacity check
// separates them: four UINT8 elements need four bytes, while four packed UINT4 elements occupy two.
TEST(TensorProtoUtilsTest, ExternalTensorCopyRejectsInsufficientDestinationCapacity) {
  std::basic_string<ORTCHAR_T> filename(ORT_TSTR("capacity_tensor_XXXXXX"));
  const std::vector<uint8_t> external_values{1, 2, 3, 4};
  TensorProto proto;
  CreateTensorWithExternalData<uint8_t>(TensorProto_DataType_UINT8, external_values, filename, proto);
  std::unique_ptr<ORTCHAR_T, decltype(&DeleteFileFromDisk)> file_deleter(
      const_cast<ORTCHAR_T*>(filename.c_str()), DeleteFileFromDisk);

  Tensor destination(DataTypeImpl::GetType<UInt4x2>(), TensorShape({4}), CPUAllocator::DefaultInstance());
  ASSERT_EQ(DataTypeImpl::GetType<uint8_t>()->Size(), destination.DataType()->Size());
  ASSERT_EQ(destination.SizeInBytes(), size_t{2});
  auto* destination_bytes = static_cast<uint8_t*>(destination.MutableDataRaw());
  destination_bytes[0] = 0xA5;
  destination_bytes[1] = 0x5A;

  Status status = utils::TensorProtoToTensor(Env::Default(), {}, proto, destination);
  EXPECT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("exceeds destination tensor capacity"));
  EXPECT_EQ(destination_bytes[0], 0xA5);
  EXPECT_EQ(destination_bytes[1], 0x5A);
}

// The element-size compatibility check must also run for external data: FLOAT (4 bytes per element) cannot be
// written into a UINT8 destination of the same shape.
TEST(TensorProtoUtilsTest, ExternalTensorCopyRejectsWiderSourceElementType) {
  std::basic_string<ORTCHAR_T> filename(ORT_TSTR("wider_tensor_XXXXXX"));
  const std::vector<float> external_values{1.0f, 0.0f, -2.0f, 3.0f};
  TensorProto proto;
  CreateTensorWithExternalData<float>(TensorProto_DataType_FLOAT, external_values, filename, proto);
  std::unique_ptr<ORTCHAR_T, decltype(&DeleteFileFromDisk)> file_deleter(
      const_cast<ORTCHAR_T*>(filename.c_str()), DeleteFileFromDisk);

  Tensor destination(DataTypeImpl::GetType<uint8_t>(), TensorShape({4}), CPUAllocator::DefaultInstance());
  ASSERT_EQ(destination.SizeInBytes(), size_t{4});
  auto destination_bytes = gsl::make_span(static_cast<uint8_t*>(destination.MutableDataRaw()), size_t{4});
  std::fill(destination_bytes.begin(), destination_bytes.end(), uint8_t{0xA5});

  Status status = utils::TensorProtoToTensor(Env::Default(), {}, proto, destination);
  EXPECT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("can not be written into Tensor type"));
  EXPECT_THAT(destination_bytes, ::testing::Each(uint8_t{0xA5}));
}

#if !defined(DISABLE_SPARSE_TENSORS)
TEST(TensorProtoUtilsTest, DenseSparseConversionPreservesTypedFloatValues) {
  TensorProto proto;
  proto.set_name("weights");
  proto.set_data_type(TensorProto_DataType_FLOAT);
  proto.add_dims(2);
  proto.add_dims(2);
  for (float value : {0.0f, 1.0f, -2.0f, 0.0f}) {
    proto.add_float_data(value);
  }
  SparseTensorProto sparse;
  ASSERT_STATUS_OK(utils::DenseTensorToSparseTensorProto(proto, {}, sparse));
  EXPECT_EQ(sparse.values().name(), "weights");
  ASSERT_EQ(sparse.values().dims_size(), 1);
  EXPECT_EQ(sparse.values().dims(0), 2);
  TensorProto restored;
  ASSERT_STATUS_OK(utils::SparseTensorProtoToDenseTensorProto(sparse, {}, restored));
  std::vector<float> actual(4);
  ASSERT_STATUS_OK(utils::UnpackTensor(restored, restored.raw_data().data(), restored.raw_data().size(),
                                       actual.data(), actual.size()));
  EXPECT_THAT(actual, ::testing::ElementsAre(0.0f, 1.0f, -2.0f, 0.0f));
}

TEST(TensorProtoUtilsTest, RejectsMismatchedExternalTensorShapeAndOversizedDenseToSparseInput) {
  std::basic_string<ORTCHAR_T> filename(ORT_TSTR("mismatched_tensor_XXXXXX"));
  const std::vector<float> external_values{1.0f, 0.0f, -2.0f, 3.0f};
  TensorProto external_proto;
  CreateTensorWithExternalData<float>(TensorProto_DataType_FLOAT, external_values, filename, external_proto);
  std::unique_ptr<ORTCHAR_T, decltype(&DeleteFileFromDisk)> file_deleter(
      const_cast<ORTCHAR_T*>(filename.c_str()), DeleteFileFromDisk);
  Tensor mismatched_destination(DataTypeImpl::GetType<float>(), TensorShape({2, 2}), CPUAllocator::DefaultInstance());
  Status external_status = utils::TensorProtoToTensor(Env::Default(), {}, external_proto, mismatched_destination);
  EXPECT_FALSE(external_status.IsOK());
  EXPECT_THAT(external_status.ErrorMessage(),
              ::testing::HasSubstr("tensor shape mismatch"));

  TensorProto oversized_dense_proto;
  oversized_dense_proto.set_name("oversized_weights");
  oversized_dense_proto.set_data_type(TensorProto_DataType_FLOAT);
  oversized_dense_proto.add_dims(2);
  for (float value : {0.0f, 1.0f, -2.0f, 0.0f}) {
    oversized_dense_proto.add_float_data(value);
  }
  SparseTensorProto sparse;
  Status sparse_status = utils::DenseTensorToSparseTensorProto(oversized_dense_proto, {}, sparse);
  EXPECT_FALSE(sparse_status.IsOK());
  EXPECT_THAT(sparse_status.ErrorMessage(),
              ::testing::HasSubstr("data field count"));
}

TEST(TensorProtoUtilsTest, DenseToSparsePreservesExternalFloatValues) {
  std::basic_string<ORTCHAR_T> filename(ORT_TSTR("sparse_float_XXXXXX"));
  const std::vector<float> expected{0.0f, 1.0f, -2.0f, 0.0f};
  TensorProto proto;
  CreateTensorWithExternalData<float>(TensorProto_DataType_FLOAT, expected,
                                      filename, proto);
  std::unique_ptr<ORTCHAR_T, decltype(&DeleteFileFromDisk)> file_deleter(
      const_cast<ORTCHAR_T*>(filename.c_str()), DeleteFileFromDisk);
  proto.set_name("external_weights");
  ASSERT_TRUE(utils::HasExternalData(proto));

  SparseTensorProto sparse;
  ASSERT_STATUS_OK(utils::DenseTensorToSparseTensorProto(proto, {}, sparse));
  EXPECT_EQ(sparse.values().name(), proto.name());
  ASSERT_EQ(sparse.values().dims_size(), 1);
  EXPECT_EQ(sparse.values().dims(0), 2);
  TensorProto restored;
  ASSERT_STATUS_OK(
      utils::SparseTensorProtoToDenseTensorProto(sparse, {}, restored));
  std::vector<float> actual(expected.size());
  ASSERT_STATUS_OK(utils::UnpackTensor(restored, restored.raw_data().data(),
                                       restored.raw_data().size(),
                                       actual.data(), actual.size()));
  EXPECT_THAT(actual, ::testing::ElementsAreArray(expected));
}

TEST(TensorProtoUtilsTest, DenseToSparseRejectsExternalPackedSubByteTypes) {
  struct PackedCase {
    TensorProto_DataType data_type;
    int64_t num_elements;
    std::vector<uint8_t> packed;
  };
  const std::vector<PackedCase> cases{
      {TensorProto_DataType_INT4, 1, {0x07}},
      {TensorProto_DataType_INT4, 4, {0x21, 0x43}},
      {TensorProto_DataType_UINT4, 1, {0x0F}},
      {TensorProto_DataType_UINT4, 4, {0x21, 0x43}},
      {TensorProto_DataType_INT2, 1, {0x01}},
      {TensorProto_DataType_INT2, 8, {0x1B, 0xE4}},
      {TensorProto_DataType_UINT2, 1, {0x03}},
      {TensorProto_DataType_UINT2, 8, {0x1B, 0xE4}},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "data_type=" << test_case.data_type
                 << " num_elements=" << test_case.num_elements);
    std::basic_string<ORTCHAR_T> filename(ORT_TSTR("sparse_packed_XXXXXX"));
    TensorProto proto;
    CreateTensorWithExternalData<uint8_t>(test_case.data_type, test_case.packed,
                                          filename, proto);
    std::unique_ptr<ORTCHAR_T, decltype(&DeleteFileFromDisk)> file_deleter(
        const_cast<ORTCHAR_T*>(filename.c_str()), DeleteFileFromDisk);
    // The file contains packed bytes; the shape counts logical elements.
    proto.set_dims(0, test_case.num_elements);
    ASSERT_TRUE(utils::HasExternalData(proto));
    ASSERT_FALSE(utils::HasRawData(proto));
    std::vector<uint8_t> unpacked;
    ASSERT_STATUS_OK(utils::UnpackInitializerData(proto, {}, unpacked));
    EXPECT_THAT(unpacked, ::testing::ElementsAreArray(test_case.packed));

    SparseTensorProto sparse;
    sparse.mutable_values()->set_name("unchanged");
    const auto before = sparse.SerializeAsString();
    const auto status =
        utils::DenseTensorToSparseTensorProto(proto, {}, sparse);
    EXPECT_FALSE(status.IsOK());
    EXPECT_THAT(
        status.ErrorMessage(),
        ::testing::HasSubstr("does not support sub-byte tensor data types"));
    EXPECT_EQ(sparse.SerializeAsString(), before);
  }
}

// Well-formed packed sub-byte tensors are rejected as unsupported. The one-element cases have a one-byte buffer
// that also satisfies the later data-size check, so they depend on the explicit sub-byte rejection alone.
TEST(TensorProtoUtilsTest, DenseToSparseRejectsPackedSubByteTypes) {
  struct PackedCase {
    TensorProto_DataType data_type;
    int64_t num_elements;
    std::vector<uint8_t> packed;
  };
  const std::vector<PackedCase> cases{
      {TensorProto_DataType_INT4, 1, {0x07}},
      {TensorProto_DataType_INT4, 4, {0x21, 0x43}},
      {TensorProto_DataType_UINT4, 1, {0x0F}},
      {TensorProto_DataType_UINT4, 4, {0x21, 0x43}},
      {TensorProto_DataType_INT2, 1, {0x01}},
      {TensorProto_DataType_INT2, 8, {0x1B, 0xE4}},
      {TensorProto_DataType_UINT2, 1, {0x03}},
      {TensorProto_DataType_UINT2, 8, {0x1B, 0xE4}},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(::testing::Message() << "data_type=" << test_case.data_type
                                      << " num_elements=" << test_case.num_elements);
    TensorProto proto;
    proto.set_name("packed_weights");
    proto.set_data_type(test_case.data_type);
    proto.add_dims(test_case.num_elements);
    proto.set_raw_data(test_case.packed.data(), test_case.packed.size());
    ASSERT_STATUS_OK(utils::ValidateEmbeddedTensorProtoDataSizeAndShape(proto));

    SparseTensorProto sparse;
    Status status = utils::DenseTensorToSparseTensorProto(proto, {}, sparse);
    EXPECT_FALSE(status.IsOK());
    EXPECT_THAT(status.ErrorMessage(),
                ::testing::HasSubstr("does not support sub-byte tensor data types"));
  }
}
#endif  // !defined(DISABLE_SPARSE_TENSORS)
#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(__wasm__)

}  // namespace test
}  // namespace onnxruntime
