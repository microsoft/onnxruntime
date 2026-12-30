// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/case.h"

#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "library/onnx_proto.h"
#include "library/test/test_util.h"

namespace ort_ep_op_conformance {
namespace {

namespace fs = std::filesystem;

bool WriteFile(const fs::path& path, std::string_view contents) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(contents.data(), static_cast<std::streamsize>(contents.size()));
  stream.close();
  return static_cast<bool>(stream);
}

onnx::TensorProto MakeTensor(const std::string& name, std::vector<float> values) {
  onnx::TensorProto tensor;
  tensor.set_name(name);
  tensor.set_data_type(onnx::TensorProto::FLOAT);
  tensor.add_dims(static_cast<int64_t>(values.size()));
  for (const auto value : values) {
    tensor.add_float_data(value);
  }
  return tensor;
}

void SetFloatVector(onnx::ValueInfoProto& value, const std::string& name) {
  value.set_name(name);
  auto& tensor = *value.mutable_type()->mutable_tensor_type();
  tensor.set_elem_type(onnx::TensorProto::FLOAT);
  tensor.mutable_shape()->add_dim()->set_dim_value(2);
}

class CaseTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static std::atomic<unsigned> sequence{0};
    root_ = fs::temp_directory_path() /
            ("ep_op_conformance_case_" + std::to_string(std::random_device{}()) + "_" + std::to_string(sequence++));
    fs::create_directories(root_);
  }

  void TearDown() override {
    std::error_code error;
    fs::remove_all(root_, error);
  }

  // Writes a valid Identity case, with the ID test::TestCaseId(name), to the case directory case-<name>, and returns
  // its manifest so tests can modify it.
  Json WriteCase(const std::string& name) {
    const auto id = test::TestCaseId(name);
    const auto directory = root_ / ("case-" + name);
    fs::create_directories(directory);
    onnx::ModelProto model;
    model.set_ir_version(10);
    auto* opset = model.add_opset_import();
    opset->set_domain("");
    opset->set_version(14);
    auto& graph = *model.mutable_graph();
    graph.set_name(id);
    auto& node = *graph.add_node();
    node.set_name("node1");
    node.set_op_type("Identity");
    node.add_input("X");
    node.add_output("Y");
    SetFloatVector(*graph.add_input(), "X");
    SetFloatVector(*graph.add_output(), "Y");
    EXPECT_TRUE(WriteFile(directory / "model.onnx", model.SerializeAsString()));
    EXPECT_TRUE(WriteFile(directory / "input_0.pb", MakeTensor("X", {1, 2}).SerializeAsString()));
    EXPECT_TRUE(WriteFile(directory / "output_0.pb", MakeTensor("Y", {1, 2}).SerializeAsString()));
    Json dataset{{"inputs", Json::array({"input_0.pb"})}, {"outputs", Json::array({"output_0.pb"})}};
    Json manifest{{"schema_version", 1},
                  {"id", id},
                  {"model", "model.onnx"},
                  {"required_nodes", Json::array({"node1"})},
                  {"datasets", Json::array({dataset})},
                  {"comparison", {{"Y", {{"atol", 0}, {"rtol", 0}, {"nan_equal", true}}}}},
                  {"source", {{"definition", "test.json"}}}};
    SaveManifest(name, manifest);
    return manifest;
  }

  void SaveManifest(const std::string& name, const Json& manifest) {
    EXPECT_TRUE(WriteFile(root_ / ("case-" + name) / "case.json", manifest.dump()));
  }

  // Writes root_'s cases manifest, listing the IDs test::TestCaseId(name) of names.
  void WriteCasesManifest(const std::vector<std::string>& names) {
    Json ids = Json::array();
    for (const auto& name : names) {
      ids.push_back(test::TestCaseId(name));
    }
    EXPECT_TRUE(WriteFile(root_ / "cases.json", Json{{"schema_version", 1}, {"case_ids", ids}}.dump()));
  }

  std::string LoadError(const std::string& name) {
    auto loaded = LoadCase(root_ / ("case-" + name));
    EXPECT_FALSE(loaded.IsOK());
    return loaded.GetStatus().Message();
  }

  fs::path root_;
};

TEST_F(CaseTest, LoadsValidCase) {
  WriteCase("a");
  auto loaded = LoadCase(root_ / "case-a");
  ASSERT_TRUE(loaded.IsOK()) << loaded.GetStatus().Message();
  const auto& test_case = loaded.Value();
  EXPECT_EQ(test_case.Id(), test::TestCaseId("a"));
  EXPECT_FALSE(test_case.Model().empty());

  // The case's other parts are internal to the library, so check them by running the case.
  test::FakeEpCaseRunner runner;
  auto result = runner.Run(test_case);
  EXPECT_EQ(result.outcome, Outcome::kPass) << result.reason;
  ASSERT_EQ(runner.behavior.inputs.size(), 1U);
  ASSERT_EQ(runner.behavior.inputs[0].size(), 1U);
  EXPECT_EQ(runner.behavior.inputs[0][0].name, "X");
  EXPECT_EQ(runner.behavior.inputs[0][0].values, (std::vector<float>{1, 2}));
  EXPECT_EQ(result.source.at("definition"), "test.json");

  runner.behavior.output = {1, 2.0001f};
  result = runner.Run(test_case);
  EXPECT_EQ(result.reason, "Output mismatch at element 1") << "the case's zero tolerances apply";

  runner.behavior.assignments = {{"node1", "OtherEP", "Identity"}};
  EXPECT_EQ(runner.Run(test_case).phase, "assignment") << "node1 is required";
}

TEST_F(CaseTest, RejectsInvalidManifests) {
  auto manifest = WriteCase("a");
  manifest["extra"] = 1;
  SaveManifest("a", manifest);
  EXPECT_EQ(LoadError("a"), "Unsupported field: extra");

  manifest.erase("extra");
  manifest.erase("source");
  SaveManifest("a", manifest);
  EXPECT_EQ(LoadError("a"), "Missing field: source");

  manifest["source"] = Json::object();
  SaveManifest("a", manifest);
  EXPECT_EQ(LoadError("a"), "Case must retain source provenance");

  manifest["source"] = {{"definition", "test.json"}};
  manifest["model"] = "../model.onnx";
  SaveManifest("a", manifest);
  EXPECT_EQ(LoadError("a"), "Case paths cannot escape case directory");

  manifest["model"] = 3;
  SaveManifest("a", manifest);
  EXPECT_EQ(LoadError("a"), "Case paths must be strings");

  manifest["model"] = "model.onnx";
  manifest["id"] = "a";
  SaveManifest("a", manifest);
  EXPECT_EQ(LoadError("a"), "Invalid case ID: a");

  manifest["id"] = test::TestCaseId("a");
  manifest["required_nodes"] = Json::array({"missing"});
  SaveManifest("a", manifest);
  EXPECT_EQ(LoadError("a"), "Required node absent from model: missing");

  manifest["required_nodes"] = Json::array({"node1"});
  manifest["schema_version"] = 2;
  SaveManifest("a", manifest);
  EXPECT_EQ(LoadError("a"), "Unsupported case version");

  manifest["schema_version"] = 1;
  manifest["comparison"]["Y"]["atol"] = -1;
  SaveManifest("a", manifest);
  EXPECT_EQ(LoadError("a"), "Comparison tolerances must be finite and nonnegative");

  manifest["comparison"]["Y"]["atol"] = 0;
  manifest["datasets"] = Json::array();
  SaveManifest("a", manifest);
  EXPECT_EQ(LoadError("a"), "Case has no datasets");

  EXPECT_TRUE(WriteFile(root_ / "case-a" / "case.json", "{not json"));
  EXPECT_EQ(LoadError("a").rfind("Invalid JSON: ", 0), 0U);
}

TEST_F(CaseTest, RejectsFeedsThatDoNotMatchModelInputs) {
  WriteCase("a");
  EXPECT_TRUE(WriteFile(root_ / "case-a" / "input_0.pb", MakeTensor("Z", {1, 2}).SerializeAsString()));
  EXPECT_EQ(LoadError("a"), "Missing model input: X");

  auto manifest = WriteCase("b");
  EXPECT_TRUE(WriteFile(root_ / "case-b" / "input_1.pb", MakeTensor("Z", {1, 2}).SerializeAsString()));
  manifest["datasets"][0]["inputs"].push_back("input_1.pb");
  SaveManifest("b", manifest);
  EXPECT_EQ(LoadError("b"), "Input is not a model input: Z");
}

TEST_F(CaseTest, RejectsTensorNamesWithNul) {
  WriteCase("a");
  const std::string name("Y\0aux", 5);
  EXPECT_TRUE(WriteFile(root_ / "case-a" / "output_0.pb", MakeTensor(name, {1, 2}).SerializeAsString()));
  EXPECT_EQ(LoadError("a"), "Tensor names cannot contain NUL characters");
}

TEST_F(CaseTest, LoadsDirectoriesOfCases) {
  WriteCase("b");
  WriteCase("a");
  WriteCasesManifest({"a", "b"});
  auto loaded = LoadCases(root_);
  ASSERT_TRUE(loaded.IsOK()) << loaded.GetStatus().Message();
  ASSERT_EQ(loaded.Value().size(), 2U);
  EXPECT_EQ(loaded.Value()[0].Id(), test::TestCaseId("a"));

  auto single = LoadCases(root_ / "case-b");
  ASSERT_TRUE(single.IsOK());
  EXPECT_EQ(single.Value().size(), 1U);

  auto duplicate = WriteCase("c");
  duplicate["id"] = test::TestCaseId("a");
  SaveManifest("c", duplicate);
  const auto message = LoadCases(root_).GetStatus().Message();
  EXPECT_NE(message.find("case-c: Duplicate case ID: " + test::TestCaseId("a")), std::string::npos) << message;

  fs::create_directories(root_ / "empty");
  const auto empty = LoadCases(root_ / "empty").GetStatus().Message();
  EXPECT_EQ(empty.rfind("Neither case.json nor cases.json found in ", 0), 0U) << empty;
  EXPECT_FALSE(LoadCases(root_ / "missing").IsOK());
}

TEST_F(CaseTest, ChecksCasesManifest) {
  WriteCase("a");
  WriteCase("b");
  WriteCase("c");
  WriteCasesManifest({"a", "b", "c"});
  ASSERT_TRUE(LoadCases(root_).IsOK());

  fs::remove_all(root_ / "case-b");
  auto message = LoadCases(root_).GetStatus().Message();
  EXPECT_TRUE(message.ends_with("cases.json: Cases don't match the cases manifest; missing: " + test::TestCaseId("b")))
      << message;

  WriteCasesManifest({"a"});
  message = LoadCases(root_).GetStatus().Message();
  EXPECT_TRUE(message.ends_with("; unexpected: " + test::TestCaseId("c"))) << message;

  EXPECT_TRUE(fs::copy_file(root_ / "case-a" / "case.json", root_ / "case.json"));
  message = LoadCases(root_).GetStatus().Message();
  EXPECT_EQ(message.rfind("Directory has both case.json and cases.json: ", 0), 0U) << message;
}

TEST_F(CaseTest, RejectsInvalidCasesManifests) {
  WriteCase("a");
  const auto error = [this](const std::string& manifest) {
    EXPECT_TRUE(WriteFile(root_ / "cases.json", manifest));
    return LoadCases(root_).GetStatus().Message();
  };
  const auto id = test::TestCaseId("a");
  const Json valid{{"schema_version", 1}, {"case_ids", Json::array({id})}};
  const auto with = [&valid](const char* field, const Json& value) {
    auto manifest = valid;
    manifest[field] = value;
    return manifest.dump();
  };
  auto without_ids = valid;
  without_ids.erase("case_ids");
  for (const auto& [manifest, expected] : std::vector<std::pair<std::string, std::string>>{
           {with("schema_version", 2), "Unsupported cases manifest version"},
           {with("extra", 1), "Unsupported field: extra"},
           {without_ids.dump(), "Missing field: case_ids"},
           {with("case_ids", Json::array()), "Cases manifest lists no cases"},
           {with("case_ids", Json::array({"a"})), "Invalid case ID: a"},
           {with("case_ids", Json::array({id, id})), "Duplicate case ID: " + id}}) {
    const auto message = error(manifest);
    EXPECT_TRUE(message.ends_with("cases.json: " + expected)) << message;
  }
  EXPECT_NE(error("{").find("cases.json: Invalid JSON"), std::string::npos);
}

TEST_F(CaseTest, LoadErrorsNameTheCase) {
  WriteCase("a");
  auto manifest = WriteCase("b");
  WriteCasesManifest({"a", "b"});
  manifest["required_nodes"] = Json::array({"missing"});
  SaveManifest("b", manifest);
  const auto message = LoadCases(root_).GetStatus().Message();
  EXPECT_NE(message.find("case-b: Required node absent from model: missing"), std::string::npos) << message;
}

TEST(CaseCreateTest, RejectsInvalidParts) {
  const auto create_error = [](std::string id, std::vector<Dataset> datasets, Comparison comparison = {0, 0, true},
                               std::vector<std::string> required_nodes = {"node1"}) {
    auto created = Case::Create(std::move(id), test::IdentityModel(), std::move(required_nodes), std::move(datasets),
                                {{"Y", comparison}}, {{"definition", "test.json"}});
    EXPECT_FALSE(created.IsOK());
    return created.GetStatus().Message();
  };
  const auto id = test::TestCaseId("a");
  EXPECT_EQ(create_error(id, {}), "Case has no datasets");
  EXPECT_EQ(create_error(id, {test::IdentityDataset()}, {-1, 0, true}),
            "Comparison tolerances must be finite and nonnegative");
  EXPECT_EQ(create_error(id, {test::IdentityDataset()}, {0, 0, true}, {"missing"}),
            "Required node absent from model: missing");

  auto mismatched = test::IdentityDataset();
  mismatched.inputs[0].values = {1};
  EXPECT_EQ(create_error(id, {mismatched}), "Tensor values don't match its shape: X");

  auto created = Case::Create(id, test::IdentityModel(), {"node1"}, {test::IdentityDataset()}, {},
                              {{"definition", "test.json"}});
  EXPECT_EQ(created.GetStatus().Message(), "Unexpected comparison entry");
}

TEST(CaseCreateTest, ValidatesCaseIds) {
  const auto create = [](std::string id) {
    return Case::Create(std::move(id), test::IdentityModel(), {"node1"}, {test::IdentityDataset()},
                        {{"Y", {0, 0, true}}}, {{"definition", "test.json"}});
  };
  for (const char* id : {"ai.onnx.Mul.opset14.vector", "ai.onnx.ml.Binarizer.opset1.x", "com.ms-x.Op_1.opset10.v_2"}) {
    EXPECT_TRUE(create(id).IsOK()) << id;
  }
  for (const char* id : {"", "a", "ai.onnx.Mul", "ai.onnx.Mul.opset014.vector", "ai.onnx.Mul.opset0.vector",
                         "ai.onnx.Mul.opset14.vec-tor", "ai.onnx.Mul.opset14.", ".Mul.opset14.vector",
                         "ai..onnx.Mul.opset14.vector", "ai.onnx.M-ul.opset14.vector", "ai.onnx.opset1.opset14.vector",
                         "ai.onnx.Mul.v14.vector"}) {
    EXPECT_EQ(create(id).GetStatus().Message(), std::string("Invalid case ID: ") + id);
  }
}

TEST_F(CaseTest, RejectsCaseDirectoryWithoutManifest) {
  WriteCase("a");
  WriteCasesManifest({"a", "b"});
  fs::create_directories(root_ / "case-b");
  const auto message = LoadCases(root_).GetStatus().Message();
  EXPECT_EQ(message.rfind("Case directory has no case.json: ", 0), 0U) << message;
}

}  // namespace
}  // namespace ort_ep_op_conformance
