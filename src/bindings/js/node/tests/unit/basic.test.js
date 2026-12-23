// -*- coding: utf-8 -*-
// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

const { addon: ov } = require("../..");
const assert = require("assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { after, describe, it, before, beforeEach } = require("node:test");
const {
  testModels,
  compareModels,
  isModelAvailable,
  sleep,
  generateImage,
} = require("../utils.js");

describe("ov basic tests.", () => {
  const { testModelFP32 } = testModels;
  let core = null;
  let model = null;
  let compiledModel = null;
  let modelLike = null;
  let outDir = null;

  before(async () => {
    outDir = await fs.promises.mkdtemp(path.join(os.tmpdir(), "ov_js_out_"));
    await isModelAvailable(testModelFP32);
  });

  beforeEach(() => {
    core = new ov.Core();
    model = core.readModelSync(testModelFP32.xml);
    compiledModel = core.compileModelSync(model, "CPU");
    modelLike = [model, compiledModel];
  });

  after(async () => {
    // Wait to ensure the model file is released
    await sleep(1);
    await fs.promises.rm(outDir, { recursive: true });
  });

  it("Core.getAvailableDevices()", () => {
    const devices = core.getAvailableDevices();

    assert.ok(devices.includes("CPU"));
  });

  describe("ov.saveModelSync()", () => {
    it("saveModelSync(model, path, compressToFp16=true)", () => {
      const xmlPath = path.join(outDir, `${model.getName()}_fp16.xml`);
      assert.doesNotThrow(() => ov.saveModelSync(model, xmlPath, true));

      const savedModel = core.readModelSync(xmlPath);
      assert.doesNotThrow(() => compareModels(model, savedModel));
    });

    it("saveModelSync(model, path, compressToFp16)", () => {
      const xmlPath = path.join(outDir, `${model.getName()}_fp32.xml`);
      assert.doesNotThrow(() => ov.saveModelSync(model, xmlPath));

      const savedModel = core.readModelSync(xmlPath);
      assert.ok(savedModel instanceof ov.Model);
      assert.doesNotThrow(() => compareModels(model, savedModel));
    });
    it("saveModelSync(model, path, compressToFp16=false)", () => {
      const xmlPath = path.join(outDir, `${model.getName()}_fp32.xml`);
      assert.doesNotThrow(() => ov.saveModelSync(model, xmlPath, false));

      const savedModel = core.readModelSync(xmlPath);
      assert.doesNotThrow(() => compareModels(model, savedModel));
    });

    it("saveModelSync(model) throws", () => {
      const expectedMsg = (
        "'saveModelSync' method called with incorrect parameters.\n" +
        "Provided signature: (object) \n" +
        "Allowed signatures:\n" +
        "- (Model, string)\n" +
        "- (Model, string, boolean)\n"
      ).replace(/[()]/g, "\\$&");

      assert.throws(() => ov.saveModelSync(model), new RegExp(expectedMsg));
    });

    it("saveModelSync(model, path) throws with incorrect path", () => {
      const expectedMsg = (
        "Path for xml file doesn't " + "contains file name with 'xml' extension"
      ).replace(/[()]/g, "\\$&");

      const noXmlPath = `${outDir}${model.getName()}_fp32`;
      assert.throws(() => ov.saveModelSync(model, noXmlPath), new RegExp(expectedMsg));
    });
  });

  describe("Core.getVersions()", () => {
    it("getVersions(validDeviceName: string)", () => {
      const deviceVersion = core.getVersions("CPU");
      assert.strictEqual(typeof deviceVersion, "object");
      assert.strictEqual(typeof deviceVersion.CPU, "object");
      assert.strictEqual(typeof deviceVersion.CPU.buildNumber, "string");
      assert.strictEqual(typeof deviceVersion.CPU.description, "string");
    });

    it("getVersions() entry has a non-enumerable toString()", () => {
      const cpuVersion = core.getVersions("CPU").CPU;
      assert.ok(cpuVersion.toString().includes(cpuVersion.buildNumber));
      assert.deepStrictEqual(Object.keys(cpuVersion), ["buildNumber", "description"]);
    });

    it("getVersions() throws if no arguments are passed", () => {
      assert.throws(() => core.getVersions(), {
        message: "getVersions() method expects 1 argument of string type.",
      });
    });

    it("getVersions() throws with non string coercable arg.", () => {
      assert.throws(() => core.getVersions({ deviceName: "CPU" }));
    });

    it("getVersions() throws for an invalid device list", () => {
      assert.throws(() => core.getVersions("BATCH:CPU,GPU"), /BATCH accepts only one device/);
    });
  });

  describe("ov.getOpenvinoVersion()", () => {
    it("returns a Version object with string fields", () => {
      const version = ov.getOpenvinoVersion();
      assert.strictEqual(typeof version, "object");
      assert.strictEqual(typeof version.buildNumber, "string");
      assert.strictEqual(typeof version.description, "string");
    });

    it("toString() returns a formatted string with the build number", () => {
      const version = ov.getOpenvinoVersion();
      const formatted = version.toString();
      assert.strictEqual(typeof formatted, "string");
      assert.ok(formatted.includes(version.buildNumber));
      assert.deepStrictEqual(Object.keys(version), ["buildNumber", "description"]);
    });
  });

  it("CompiledModel type", () => {
    assert.ok(compiledModel instanceof ov.CompiledModel);
  });

  it("compileModel.createInferRequest()", () => {
    const ir = compiledModel.createInferRequest();
    assert.ok(ir instanceof ov.InferRequest);
  });

  describe("Core.compileModelSync()", () => {
    const tput = { PERFORMANCE_HINT: "THROUGHPUT" };

    it("compileModelSync(model:Model, deviceName: string, config: {}) ", () => {
      const cm = core.compileModelSync(model, "CPU", tput);
      assert.deepStrictEqual(cm.output(0).shape, [1, 10]);
    });

    it("compileModelSync(model_path, deviceName, config: {}) ", () => {
      const cm = core.compileModelSync(testModelFP32.xml, "CPU", tput);
      assert.equal(cm.inputs.length, 1);
    });

    it("compileModelSync(model:model_path, deviceName: string) ", () => {
      const cm = core.compileModelSync(testModelFP32.xml, "CPU");
      assert.ok(cm instanceof ov.CompiledModel);
      assert.deepStrictEqual(cm.output(0).shape, [1, 10]);
    });

    it("compileModelSync(model, device, configOfTypeString) throws", () => {
      const expectedMsg = (
        "'compileModelSync' method called with incorrect parameters.\n" +
        "Provided signature: (object, string, string) \n" +
        "Allowed signatures:\n" +
        "- (string, string)\n" +
        "- (Model, string)\n" +
        "- (string, string, object)\n" +
        "- (Model, string, object)\n"
      ).replace(/[()]/g, "\\$&");

      assert.throws(() => core.compileModelSync(model, "CPU", "string"), new RegExp(expectedMsg));
    });

    it("compileModelSync(model, device, invalidConfig) throws", () => {
      assert.throws(
        () => core.compileModelSync(model, "CPU", { PERFORMANCE_HINT: tput }),
        /Cannot convert to ov::Any/,
      );
    });

    it("compileModelSync(model) throws with invalid number of args", () => {
      const expectedMsg = (
        "'compileModelSync' method called with incorrect parameters.\n" +
        "Provided signature: (object) \n" +
        "Allowed signatures:\n" +
        "- (string, string)\n" +
        "- (Model, string)\n" +
        "- (string, string, object)\n" +
        "- (Model, string, object)\n"
      ).replace(/[()]/g, "\\$&");

      assert.throws(() => core.compileModelSync(model), new RegExp(expectedMsg));
    });

    it("compileModelSync(invalid path to model) - C++ API error", () => {
      assert.throws(
        () => core.compileModelSync("invalid_path.xml", "CPU"),
        /Could not open the file/,
      );
    });
  });

  describe("Core.compileModel()", () => {
    const tput = { PERFORMANCE_HINT: "THROUGHPUT" };

    it("compileModel(model:Model, deviceName: string, config: {}) ", async () => {
      const cm = await core.compileModel(model, "CPU", tput);
      assert.deepStrictEqual(cm.output(0).shape, [1, 10]);
    });

    it("compileModel(model:Model) returns Promise<CompiledModel>", async () => {
      const promise = core.compileModel(model, "CPU");
      assert.ok(promise instanceof Promise);
      const cm = await promise;
      assert.ok(cm instanceof ov.CompiledModel);
      assert.ok(cm.createInferRequest());
    });

    it("compileModel(model_path) returns Promise<CompiledModel>", async () => {
      const promise = core.compileModel(testModelFP32.xml, "CPU");
      assert.ok(promise instanceof Promise);
      const cm = await promise;
      assert.ok(cm instanceof ov.CompiledModel);
      assert.ok(cm.createInferRequest());
    });

    it("compileModel(model_path, deviceName, config: {}) ", async () => {
      const cm = await core.compileModel(testModelFP32.xml, "CPU", tput);
      assert.equal(cm.inputs.length, 1);
    });

    it("compileModel(model:model_path, deviceName: string) ", async () => {
      const cm = await core.compileModel(testModelFP32.xml, "CPU");
      assert.deepStrictEqual(cm.output(0).shape, [1, 10]);
    });

    it("compileModel(model, device, invalidconfig) throws", async () => {
      await assert.rejects(
        async () => await core.compileModel(model, "CPU", "string"),
        /'compileModel' method called with incorrect parameters/,
      );
    });

    it("compileModel(model, device, invalidConfig) throws", async () => {
      await assert.rejects(
        async () => await core.compileModel(model, "CPU", { PERFORMANCE_HINT: tput }),
        /Cannot convert to ov::Any/,
      );
    });

    it("compileModel(model) throws with invalid number of args", async () => {
      await assert.rejects(
        async () => await core.compileModel(model),
        /'compileModel' method called with incorrect parameters/,
      );
    });

    it("compileModel(invalid device) - C++ API error", async () => {
      await assert.rejects(
        async () => await core.compileModel(model, "DEVICE"),
        /Device .* is not registered/,
      );
    });

    it("compileModel(invalid path to model) - C++ API error", async () => {
      await assert.rejects(
        async () => await core.compileModel("invalid_path.xml", "CPU"),
        /Could not open the file/,
      );
    });
  });

  describe("ov.Model/ov.CompiledModel output()", () => {
    it("model.output() type", () => {
      assert.ok(model.output() instanceof ov.Output);
    });

    it("compiledModel.output() type", () => {
      assert.ok(compiledModel.output() instanceof ov.ConstOutput);
    });

    it("does not expose setNames() on compiled model outputs", () => {
      assert.strictEqual(compiledModel.output().setNames, undefined);
    });

    it("output() methods/properties", () => {
      modelLike.forEach((obj) => {
        assert.strictEqual(obj.outputs.length, 1);
        // tests for an obj with one output
        assert.strictEqual(obj.output().toString(), "fc_out");
        assert.strictEqual(obj.output(0).toString(), "fc_out");
        assert.strictEqual(obj.output("fc_out").toString(), "fc_out");
        assert.deepStrictEqual(obj.output(0).shape, [1, 10]);
        assert.deepStrictEqual(obj.output(0).getShape(), [1, 10]);
        assert.strictEqual(obj.output().getAnyName(), "fc_out");
        assert.strictEqual(obj.output().anyName, "fc_out");
      });
    });

    it("output() throws for unknown tensor name or out of range index", () => {
      modelLike.forEach((obj) => {
        assert.throws(() => obj.output("nonexistent_output"), /nonexistent_output/);
        assert.throws(() => obj.output(1e9), Error);
        assert.throws(() => obj.output(-1), Error);
        assert.throws(() => obj.output(2 ** 32), Error);
        assert.throws(() => obj.output(0.7), Error);
        assert.throws(() => obj.output(NaN), Error);
      });
    });

    it("output() throws for invalid arguments", () => {
      modelLike.forEach((obj) => {
        assert.throws(() => obj.output({}), Error);
        assert.throws(() => obj.output(0, 1), Error);
      });
      assert.throws(() => model.output({}), /method called with incorrect parameters/);
      assert.throws(() => model.output(0, 1), /Invalid number of arguments -> 2/);
    });
  });

  describe("ov.Model/ov.CompiledModel input()", () => {
    it("ov.Model.input() type", () => {
      assert.ok(model.input() instanceof ov.Output);
    });

    it("ov.CompiledModel.input() type", () => {
      assert.ok(compiledModel.input() instanceof ov.ConstOutput);
    });

    it("sets model input names", () => {
      const input = model.input();
      input.setNames(["renamed_input"]);

      assert.strictEqual(input.anyName, "renamed_input");
      assert.strictEqual(model.input("renamed_input").anyName, "renamed_input");

      input.setNames(["replacement_input"]);
      assert.strictEqual(input.anyName, "replacement_input");
      assert.throws(() => model.input("renamed_input"), /renamed_input/);

      input.setNames([]);
      assert.throws(() => input.anyName);
    });

    it("validates model input names", () => {
      assert.throws(() => model.input().setNames("renamed_input"), /must be of type Array/);
      assert.throws(() => model.input().setNames(["valid", 1]), /must contain only strings/);
      assert.throws(() => model.input().setNames(["a"], 1), /expects exactly one array argument/);
      assert.throws(() => new ov.Output().setNames(["a"]));
    });

    it("input() methods/properties", () => {
      modelLike.forEach((obj) => {
        assert.strictEqual(typeof obj.input(), "object");
        assert.strictEqual(obj.inputs.length, 1);
        assert.strictEqual(obj.input().toString(), "data");
        assert.strictEqual(obj.input(0).toString(), "data");
        assert.strictEqual(obj.input("data").toString(), "data");
        assert.strictEqual(obj.input().getAnyName(), "data");
        assert.strictEqual(obj.input().anyName, "data");

        assert.deepStrictEqual(obj.input(0).shape, testModelFP32.inputShape);
        assert.deepStrictEqual(obj.input(0).getShape(), testModelFP32.inputShape);
      });
    });

    it("input() throws for unknown tensor name or out of range index", () => {
      modelLike.forEach((obj) => {
        assert.throws(() => obj.input("nonexistent_input"), /nonexistent_input/);
        assert.throws(() => obj.input(1e9), Error);
        assert.throws(() => obj.input(-1), Error);
        assert.throws(() => obj.input(2 ** 32), Error);
        assert.throws(() => obj.input(0.7), Error);
        assert.throws(() => obj.input(NaN), Error);
      });
    });

    it("input() throws for invalid arguments", () => {
      modelLike.forEach((obj) => {
        assert.throws(() => obj.input({}), Error);
        assert.throws(() => obj.input(0, 1), Error);
      });
      assert.throws(() => model.input({}), /method called with incorrect parameters/);
      assert.throws(() => model.input(0, 1), /Invalid number of arguments -> 2/);
    });

    it("input().shape throws for a dynamic shape", () => {
      model.reshape("[?,3,32,32]");
      const dynamicCompiledModel = core.compileModelSync(model, "CPU");
      [model, dynamicCompiledModel].forEach((obj) => {
        assert.throws(() => obj.input().shape, /dynamic shape/);
        assert.throws(() => obj.input().getShape(), /dynamic shape/);
      });
    });
  });

  describe("Test exportModel()/importModel()", () => {
    let tensor = null;
    let userStream = null;
    let res1 = null;

    before(() => {
      tensor = generateImage(testModelFP32.inputShape);
      const core = new ov.Core();
      const model = core.readModelSync(testModelFP32.xml);
      const compiledModel = core.compileModelSync(model, "CPU");
      userStream = compiledModel.exportModelSync();
      const inferRequest = compiledModel.createInferRequest();
      res1 = inferRequest.infer([tensor]);
    });

    it("Test importModelSync(Buffer, device)", () => {
      const newCompiled = core.importModelSync(userStream, "CPU");
      assert.ok(newCompiled instanceof ov.CompiledModel);
      const newInferRequest = newCompiled.createInferRequest();
      const res2 = newInferRequest.infer([tensor]);

      assert.deepStrictEqual(res1["fc_out"].data[0], res2["fc_out"].data[0]);
    });

    it("Test importModelSync(Buffer, device, config)", () => {
      const newCompiled = core.importModelSync(userStream, "CPU", {
        NUM_STREAMS: 1,
      });
      const newInferRequest = newCompiled.createInferRequest();
      const res2 = newInferRequest.infer([tensor]);

      assert.deepStrictEqual(res1["fc_out"].data[0], res2["fc_out"].data[0]);
    });

    it("Test importModelSync with invalid model argument throws", () => {
      assert.throws(
        () => core.importModelSync(model, "CPU"),
        /'importModelSync' method called with incorrect parameters./,
      );
    });

    it("importModelSync(Buffer, device) - C++ API error", () => {
      assert.throws(
        () => core.importModelSync(userStream, "DEVICE"),
        /Device .* is not registered/,
      );
    });

    it("Test importModelSync with invalid device argument throws", () => {
      assert.throws(
        () => core.importModelSync(userStream, tensor),
        /'importModelSync' method called with incorrect parameters./,
      );
    });
    it("Test importModelSync(Buffer, device, config: tensor) throws", () => {
      assert.throws(
        () => core.importModelSync(userStream, "CPU", tensor),
        /NotFound: Unsupported property 0 by CPU plugin./,
      );
    });

    it("Test importModelSync(Buffer, device, config: string) throws", () => {
      const testString = "test";
      assert.throws(
        () => core.importModelSync(userStream, "CPU", testString),
        /'importModelSync' method called with incorrect parameters./,
      );
    });

    it("Test importModelSync(Buffer, device, config: unsupported property) \
    throws", () => {
      assert.throws(
        () => core.importModelSync(userStream, "CPU", { NPU_DEVICE_TOTAL_MEM_SIZE: 1024 }),
        /Unsupported property NPU_DEVICE_TOTAL_MEM_SIZE by CPU plugin./,
      );
    });

    it("importModel returns promise with CompiledModel", async () => {
      const promise = core.importModel(userStream, "CPU");
      assert.ok(promise instanceof Promise);
      const cm = await promise;
      assert.ok(cm instanceof ov.CompiledModel);
    });

    it("Test importModel(Buffer, device)", async () => {
      const newCompiled = await core.importModel(userStream, "CPU");
      const newInferRequest = newCompiled.createInferRequest();
      const res2 = newInferRequest.infer([tensor]);
      assert.deepStrictEqual(res1["fc_out"].data[0], res2["fc_out"].data[0]);
    });

    it("Test importModel(Buffer, device, config)", async () => {
      const newCompiled = await core.importModel(userStream, "CPU", { NUM_STREAMS: 1 });
      const newInferRequest = newCompiled.createInferRequest();
      const res2 = newInferRequest.infer([tensor]);

      assert.deepStrictEqual(res1["fc_out"].data[0], res2["fc_out"].data[0]);
    });

    it("Test importModel(Buffer, device) throws", async () => {
      await assert.rejects(
        async () => await core.importModel(model, "CPU"),
        /'importModel' method called with incorrect parameters./,
      );
    });

    it("importModel(Buffer, device) - C++ API error", async () => {
      await assert.rejects(
        async () => await core.importModel(userStream, "DEVICE"),
        /Device .* is not registered/,
      );
    });

    it("Test importModel(Buffer, device) throws", async () => {
      await assert.rejects(
        async () => await core.importModel(userStream, tensor),
        /'importModel' method called with incorrect parameters./,
      );
    });

    it("Test importModel(Buffer, device, config: string) throws", async () => {
      const testString = "test";
      await assert.rejects(
        async () => await core.importModel(userStream, "CPU", testString),
        /'importModel' method called with incorrect parameters./,
      );
    });

    it("Test importModelSync from Tensor", () => {
      const uint8Array = new Uint8Array(userStream);
      const tensorFromBuffer = new ov.Tensor(ov.element.u8, [userStream.length], uint8Array);

      const newCompiled = core.importModelSync(tensorFromBuffer, "CPU");
      assert.ok(newCompiled instanceof ov.CompiledModel);

      const newInferRequest = newCompiled.createInferRequest();
      const res2 = newInferRequest.infer([tensor]);

      assert.deepStrictEqual(res1["fc_out"].data[0], res2["fc_out"].data[0]);
    });

    it("Test importModelSync from Tensor with config", () => {
      const uint8Array = new Uint8Array(userStream);
      const tensorFromBuffer = new ov.Tensor(ov.element.u8, [userStream.length], uint8Array);

      const newCompiled = core.importModelSync(tensorFromBuffer, "CPU", {
        NUM_STREAMS: 1,
      });
      assert.ok(newCompiled instanceof ov.CompiledModel);

      const newInferRequest = newCompiled.createInferRequest();
      const res2 = newInferRequest.infer([tensor]);

      assert.deepStrictEqual(res1["fc_out"].data[0], res2["fc_out"].data[0]);
    });

    it("Test importModel from Tensor returns Promise", async () => {
      const uint8Array = new Uint8Array(userStream);
      const tensorFromBuffer = new ov.Tensor(ov.element.u8, [userStream.length], uint8Array);

      const promise = core.importModel(tensorFromBuffer, "CPU");
      assert.ok(promise instanceof Promise);
      const cm = await promise;
      assert.ok(cm instanceof ov.CompiledModel);
    });

    it("importModel(tensor, device) - C++ API error", async () => {
      const uint8Array = new Uint8Array(userStream);
      const tensorFromBuffer = new ov.Tensor(ov.element.u8, [userStream.length], uint8Array);
      await assert.rejects(
        async () => await core.importModel(tensorFromBuffer, "DEVICE"),
        /Device .* is not registered/,
      );
    });

    it("Test importModel from Tensor with config", async () => {
      const uint8Array = new Uint8Array(userStream);
      const tensorFromBuffer = new ov.Tensor(ov.element.u8, [userStream.length], uint8Array);

      const newCompiled = await core.importModel(tensorFromBuffer, "CPU", {
        NUM_STREAMS: 1,
      });

      const newInferRequest = newCompiled.createInferRequest();
      const res2 = newInferRequest.infer([tensor]);

      assert.deepStrictEqual(res1["fc_out"].data[0], res2["fc_out"].data[0]);
    });
  });
});
