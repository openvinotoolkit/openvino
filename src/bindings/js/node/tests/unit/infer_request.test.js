// -*- coding: utf-8 -*-
// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

const fs = require("node:fs/promises");
const { addon: ov } = require("../..");
const assert = require("assert");
const { describe, it, before, beforeEach } = require("node:test");
const { testModels, isModelAvailable, lengthFromShape, generateImage } = require("../utils.js");

describe("ov.InferRequest tests", () => {
  const { testModelFP32 } = testModels;
  let compiledModel = null;
  let tensorData = null;
  let tensor = null;
  let resTensor = null;
  let tensorLike = null;

  before(async () => {
    await isModelAvailable(testModelFP32);

    const core = new ov.Core();
    const model = core.readModelSync(testModelFP32.xml);
    compiledModel = core.compileModelSync(model, "CPU");

    tensorData = generateImage(testModelFP32.inputShape);
    tensor = new ov.Tensor(ov.element.f32, testModelFP32.inputShape, tensorData);
    resTensor = new ov.Tensor(ov.element.f32, testModelFP32.outputShape, tensorData.slice(-10));
    tensorLike = [tensor, tensorData];
  });

  describe("infer() method", () => {
    let inferRequest = null;
    beforeEach(() => {
      inferRequest = compiledModel.createInferRequest();
    });

    it("infer(inputData: {inputName: string]: Tensor[]/TypedArray[]}", () => {
      tensorLike.forEach((tl) => {
        const result = inferRequest.infer({ data: tl });
        assert.deepStrictEqual(Object.keys(result), ["fc_out"]);
        assert.deepStrictEqual(
          result["fc_out"].data.length,
          lengthFromShape(testModelFP32.outputShape),
        );
      });
    });

    it("Test infer(inputData: Tensor[]/TypedArray[])", () => {
      tensorLike.forEach((tl) => {
        const result = inferRequest.infer([tl]);
        assert.deepStrictEqual(Object.keys(result), ["fc_out"]);
        assert.deepStrictEqual(
          result["fc_out"].data.length,
          lengthFromShape(testModelFP32.outputShape),
        );
      });
    });

    it("Test infer(TypedArray) throws", () => {
      assert.throws(() => inferRequest.infer(tensorData), {
        message: /TypedArray cannot be passed directly into infer\(\) method./,
      });
    });

    it("Test for invalid input data", () => {
      const buffer = new ArrayBuffer(tensorData.length);
      const inputMessagePairs = [
        ["string", "Cannot create a tensor from the passed Napi::Value."],
        [tensorData.slice(-10), /Memory allocated using shape and element::type mismatch/],
        [
          new Float32Array(buffer, 4),
          /TypedArray.byteOffset must be zero for zero-copy tensor construction./,
        ],
        [{}, /Invalid argument/], // Test for object that is not Tensor
      ];

      inputMessagePairs.forEach(([tl, msg]) => {
        assert.throws(
          () => inferRequest.infer([tl]),
          { message: new RegExp(msg) },
          "infer([data]) throws",
        );

        assert.throws(
          () => inferRequest.infer({ data: tl }),
          { message: new RegExp(msg) },
          "infer({ data: tl}) throws",
        );
      });
    });
  });

  describe("inferAsync() method", () => {
    let inferRequest = null;
    before(() => {
      inferRequest = compiledModel.createInferRequest();
    });

    it("Test inferAsync(inputData: { [inputName: string]: Tensor })", async () => {
      const result = await inferRequest.inferAsync({ data: tensor });
      assert.ok(result["fc_out"] instanceof ov.Tensor);
      assert.deepStrictEqual(Object.keys(result), ["fc_out"]);
      assert.deepStrictEqual(
        result["fc_out"].data.length,
        lengthFromShape(testModelFP32.outputShape),
      );
    });

    it("Test inferAsync(inputData: Tensor[])", async () => {
      const result = await inferRequest.inferAsync([tensor]);
      assert.ok(result["fc_out"] instanceof ov.Tensor);
      assert.deepStrictEqual(Object.keys(result), ["fc_out"]);
      assert.deepStrictEqual(
        result["fc_out"].data.length,
        lengthFromShape(testModelFP32.outputShape),
      );
    });

    it("Test inferAsync rejects on incompatible tensor shape", async () => {
      const incompatibleTensor = new ov.Tensor(ov.element.f32, [1, 3, 32, 31]);

      await assert.rejects(inferRequest.inferAsync([incompatibleTensor]), /are incompatible/);
    });

    it("inferAsync returns rejected promises for invalid arguments", async () => {
      const wrongArity = /takes as an argument an array or an object/;
      const invalidTensor = /Cannot create a tensor from the passed Napi::Value/;
      await assert.rejects(inferRequest.inferAsync(), wrongArity);
      await assert.rejects(inferRequest.inferAsync([tensor], [tensor]), wrongArity);
      await assert.rejects(inferRequest.inferAsync(42), Error);
      await assert.rejects(inferRequest.inferAsync(["string"]), invalidTensor);
      await assert.rejects(inferRequest.inferAsync({ data: "string" }), invalidTensor);
    });

    it("inferAsync rejects with the original error from an input getter", async () => {
      const cause = new TypeError("Failed to read input");
      const inputs = {
        get data() {
          throw cause;
        },
      };
      await assert.rejects(inferRequest.inferAsync(inputs), (error) => error === cause);
      await inferRequest.inferAsync([tensor]);
    });
  });

  it("preserves earlier outputs when a request is reused after await", async () => {
    const core = new ov.Core();
    const model = core.readModelSync(testModels.addModel.xml);
    const request = core.compileModelSync(model, "CPU").createInferRequest();
    const input = new ov.Tensor(ov.element.f32, [2, 1], Float32Array.of(1, 2));

    const [first] = Object.values(await request.inferAsync([input, input]));
    input.data = Float32Array.of(3, 4);
    const [second] = Object.values(await request.inferAsync([input, input]));

    assert.deepStrictEqual(first.data, Float32Array.of(2, 4));
    assert.deepStrictEqual(second.data, Float32Array.of(6, 8));
  });

  it("inferAsync() assigns object inputs by name", async () => {
    const { addModel } = testModels;
    const core = new ov.Core();
    const modelXml = (await fs.readFile(addModel.xml, "utf8")).replace(
      'type="Add"',
      'type="Subtract"',
    );
    const model = core.readModelSync(Buffer.from(modelXml));
    const compiled = core.compileModelSync(model, "CPU");
    const inputNames = compiled.inputs.map((input) => input.anyName);
    const tensors = new Map(
      inputNames.map((name, index) => [
        name,
        new ov.Tensor(ov.element.f32, [2, 1], new Float32Array(2).fill(index === 0 ? 11 : 3)),
      ]),
    );
    const infer = async (inputs) => {
      const result = await compiled.createInferRequest().inferAsync(inputs);
      return Object.values(result)[0].data[0];
    };
    const namedInputs = (names) =>
      Object.fromEntries(names.map((name) => [name, tensors.get(name)]));
    const positionalInputs = (names) => names.map((name) => tensors.get(name));

    assert.strictEqual(await infer(namedInputs(inputNames)), 8);
    assert.strictEqual(await infer(namedInputs(inputNames.toReversed())), 8);
    assert.strictEqual(await infer(positionalInputs(inputNames)), 8);
    assert.strictEqual(await infer(positionalInputs(inputNames.toReversed())), -8);
  });

  describe("BigInt InferRequest support", () => {
    let core, originalModel, compiledModel, inferRequest;

    before(async () => {
      const { addModel } = testModels;
      await isModelAvailable(addModel);
      core = new ov.Core();
      originalModel = core.readModelSync(addModel.xml);
    });

    beforeEach(() => {
      const model = originalModel.clone();

      const ppp = new ov.preprocess.PrePostProcessor(model);
      ppp.input(0).tensor().setElementType(ov.element.i64);
      ppp.input(1).tensor().setElementType(ov.element.i64);
      ppp.build();

      compiledModel = core.compileModelSync(model, "CPU");
      inferRequest = compiledModel.createInferRequest();
    });

    it("infers with BigInt64Array input using Tensor objects", () => {
      const shape0 = originalModel.input(0).getShape();
      const shape1 = originalModel.input(1).getShape();
      const size0 = shape0.reduce((a, b) => a * b, 1);
      const size1 = shape1.reduce((a, b) => a * b, 1);
      const inputData0 = new BigInt64Array(size0).fill(1n);
      const inputData1 = new BigInt64Array(size1).fill(2n);

      const tensor0 = new ov.Tensor(ov.element.i64, shape0, inputData0);
      const tensor1 = new ov.Tensor(ov.element.i64, shape1, inputData1);

      assert.doesNotThrow(() => {
        const result = inferRequest.infer([tensor0, tensor1]);
        assert.ok(result);
        const outputTensor = Object.values(result)[0];
        assert.ok(outputTensor instanceof ov.Tensor);
      });
    });

    it("infers with BigUint64Array input", () => {
      const model = originalModel.clone();
      const ppp = new ov.preprocess.PrePostProcessor(model);
      ppp.input(0).tensor().setElementType(ov.element.u64);
      ppp.input(1).tensor().setElementType(ov.element.u64);
      ppp.build();
      const compiledModelU64 = core.compileModelSync(model, "CPU");
      const inferRequestU64 = compiledModelU64.createInferRequest();

      const shape0 = originalModel.input(0).getShape();
      const shape1 = originalModel.input(1).getShape();
      const size0 = shape0.reduce((a, b) => a * b, 1);
      const size1 = shape1.reduce((a, b) => a * b, 1);
      const inputData0 = new BigUint64Array(size0).fill(1n);
      const inputData1 = new BigUint64Array(size1).fill(2n);

      const tensor0 = new ov.Tensor(ov.element.u64, shape0, inputData0);
      const tensor1 = new ov.Tensor(ov.element.u64, shape1, inputData1);

      assert.doesNotThrow(() => {
        const result = inferRequestU64.infer([tensor0, tensor1]);
        assert.ok(result);
        const outputTensor = Object.values(result)[0];
        assert.ok(outputTensor instanceof ov.Tensor);
      });
    });
  });
  describe("setters", () => {
    let inferRequest = null;
    beforeEach(() => {
      inferRequest = compiledModel.createInferRequest();
    });

    it("setInputTensor(tensor)", () => {
      inferRequest.setInputTensor(tensor);
      const t1 = inferRequest.getInputTensor();
      assert.deepStrictEqual(tensor.data[0], t1.data[0]);
    });

    it("setInputTensor(object) throws if object is not a Tensor.", () => {
      assert.throws(() => inferRequest.setInputTensor({}), {
        message: /Argument #[0-9]+ must be a Tensor./,
      });
    });

    it("setInputTensor(idx, tensor)", () => {
      inferRequest.setInputTensor(0, tensor);
      const t1 = inferRequest.getInputTensor();
      assert.deepStrictEqual(tensor.data[0], t1.data[0]);
    });

    it("setInputTensor(idx, tensor) throws", () => {
      const testIdx = 10;
      assert.throws(() => inferRequest.setInputTensor(testIdx, tensor), {
        message: /Input port for index [0-9]+ was not found!/,
      });
      for (const idx of [-1, 2 ** 32]) {
        assert.throws(() => inferRequest.setInputTensor(idx, tensor), Error);
      }
    });

    it("setInputTensor(idx, object) throws if object is not a Tensor.", () => {
      assert.throws(() => inferRequest.setInputTensor(0, {}), {
        message: /Argument #[0-9]+ must be a Tensor./,
      });
    });

    it("setInputTensor(tensor, tensor) throws", () => {
      assert.throws(() => inferRequest.setInputTensor(resTensor, tensor), {
        message: / invalid argument./,
      });
    });

    it("setOutputTensor(tensor)", () => {
      inferRequest.setOutputTensor(resTensor);
      const res2 = inferRequest.getOutputTensor();
      assert.deepStrictEqual(resTensor.data[0], res2.data[0]);
    });

    it("setOutputTensor(object) throws if object is not a Tensor.", () => {
      assert.throws(() => inferRequest.setOutputTensor({}), {
        message: /Argument #[0-9]+ must be a Tensor./,
      });
    });

    it("setOutputTensor(idx, tensor) throws", () => {
      const testIdx = 10;
      assert.throws(() => inferRequest.setOutputTensor(testIdx, tensor), {
        message: /Output port for index [0-9]+ was not found!/,
      });
      for (const idx of [-1, 2 ** 32]) {
        assert.throws(() => inferRequest.setOutputTensor(idx, resTensor), Error);
      }
    });

    it("setOutputTensor(idx, tensor)", () => {
      inferRequest.setOutputTensor(0, resTensor);
      const res2 = inferRequest.getOutputTensor();
      assert.deepStrictEqual(resTensor.data[0], res2.data[0]);
    });

    it("setOutputTensor(idx, object) throws if object is not a Tensor.", () => {
      assert.throws(() => inferRequest.setOutputTensor(0, {}), {
        message: /Argument #[0-9]+ must be a Tensor./,
      });
    });

    it("setOutputTensor() - pass two tensors", () => {
      assert.throws(() => inferRequest.setOutputTensor(resTensor, tensor), {
        message: / invalid argument./,
      });
    });

    it("setTensor(string, tensor)", () => {
      inferRequest.setTensor("fc_out", resTensor);
      const res2 = inferRequest.getTensor("fc_out");
      assert.ok(res2 instanceof ov.Tensor);
      assert.deepStrictEqual(resTensor.data[0], res2.data[0]);
    });

    it("setTensor(string, object) - throws", () => {
      const testName = "testName";
      assert.throws(() => inferRequest.setTensor(testName, tensor), {
        message: /Port for tensor name testName was not found./,
      });
    });

    it("setTensor(string, object) - throws", () => {
      assert.throws(() => inferRequest.setTensor("fc_out", {}), {
        message: /Argument #[0-9]+ must be a Tensor./,
      });
    });

    it("setTensor(string, tensor) - pass one arg", () => {
      assert.throws(() => inferRequest.setTensor("fc_out"), {
        message: / invalid argument./,
      });
    });

    it("setTensor(string, tensor) - pass args in wrong order", () => {
      assert.throws(() => inferRequest.setTensor(resTensor, "fc_out"), {
        message: / invalid argument./,
      });
    });

    it("setTensor(string, tensor) - pass number as first arg", () => {
      assert.throws(() => inferRequest.setTensor(123, "fc_out"), {
        message: / invalid argument/,
      });
    });
  });

  describe("getters", () => {
    let inferRequest = null;
    beforeEach(() => {
      inferRequest = compiledModel.createInferRequest();
      inferRequest.setInputTensor(tensor);
      inferRequest.infer();
    });

    it("Test getTensor(tensorName)", () => {
      const t1 = inferRequest.getTensor("data");
      assert.ok(t1 instanceof ov.Tensor);
      assert.deepStrictEqual(tensor.data[0], t1.data[0]);
    });

    it("Test getTensor(Output)", () => {
      const input = inferRequest.getCompiledModel().input();
      const t1 = inferRequest.getTensor(input);
      assert.ok(t1 instanceof ov.Tensor);
      assert.deepStrictEqual(tensor.data[0], t1.data[0]);
    });

    it("Test getInputTensor()", () => {
      const t1 = inferRequest.getInputTensor();
      assert.ok(t1 instanceof ov.Tensor);
      assert.deepStrictEqual(tensor.data[0], t1.data[0]);
    });

    it("Test getInputTensor(idx)", () => {
      const t1 = inferRequest.getInputTensor(0);
      assert.ok(t1 instanceof ov.Tensor);
      assert.deepStrictEqual(tensor.data[0], t1.data[0]);
    });

    it("Test getOutputTensor(idx?)", () => {
      const res1 = inferRequest.getOutputTensor();
      const res2 = inferRequest.getOutputTensor(0);
      assert.ok(res1 instanceof ov.Tensor);
      assert.ok(res2 instanceof ov.Tensor);
      assert.deepStrictEqual(res1.data[0], res2.data[0]);
    });

    it("Test get{Input,Output}Tensor(idx) throws for invalid index", () => {
      for (const idx of [-1, 2 ** 32]) {
        assert.throws(() => inferRequest.getInputTensor(idx), Error);
        assert.throws(() => inferRequest.getOutputTensor(idx), Error);
      }
    });

    it("Test getCompiledModel()", () => {
      const ir = compiledModel.createInferRequest();
      const cm = ir.getCompiledModel();
      assert.ok(cm instanceof ov.CompiledModel);
      const ir2 = cm.createInferRequest();
      const res2 = ir2.infer([tensorData]);
      const res1 = ir.infer([tensorData]);
      assert.deepStrictEqual(res1["fc_out"].data[0], res2["fc_out"].data[0]);
    });
  });
});

describe("ov.InferRequest tests with missing outputs names", () => {
  const { modelV3Small } = testModels;
  let compiledModel = null;
  let tensorData = null;
  let tensor = null;
  let inferRequest = null;

  before(async () => {
    await isModelAvailable(modelV3Small);

    const core = new ov.Core();

    let modelData = await fs.readFile(modelV3Small.xml, "utf8");
    const weights = await fs.readFile(modelV3Small.bin);
    modelData = modelData.replace('names="MobilenetV3/Predictions/Softmax:0"', "");
    const model = await core.readModel(Buffer.from(modelData, "utf8"), weights);

    compiledModel = await core.compileModel(model, "CPU");
    inferRequest = compiledModel.createInferRequest();

    tensorData = generateImage(modelV3Small.inputShape);
    tensor = new ov.Tensor(ov.element.f32, modelV3Small.inputShape, tensorData);
  });

  it("Test infer(inputData: Tensor[])", () => {
    const result = inferRequest.infer([tensor]);
    assert.deepStrictEqual(Object.keys(result).length, 1);
  });

  it("Test inferAsync(inputData: Tensor[])", async () => {
    const result = await inferRequest.inferAsync([tensor]);
    assert.deepStrictEqual(Object.keys(result).length, 1);
  });
});

describe("GC safety infer() / inferAsync()", () => {
  const { reluLargeModel } = testModels;
  const iterationCount = 5;
  const elementCount = lengthFromShape(reluLargeModel.inputShape);
  let compiledModel = null;
  let inferRequest = null;

  before(() => {
    const core = new ov.Core();
    const model = core.readModelSync(reluLargeModel.xml);
    compiledModel = core.compileModelSync(model, "CPU");
    inferRequest = compiledModel.createInferRequest();
  });

  it("original TypedArray is alive during infer()", async () => {
    function testInfer() {
      const inputData = new Float32Array(elementCount).fill(128.0);
      const tensor = new ov.Tensor(ov.element.f32, reluLargeModel.inputShape, inputData);
      return inferRequest.infer({ [reluLargeModel.inputName]: tensor });
    }

    const results = [];
    for (let i = 0; i < iterationCount; i++) {
      results.push(testInfer());
    }
    for (const result of results) {
      const data = result["relu_out"].getData();
      assert.strictEqual(data[0], 128.0, "First element should be 128");
      assert.strictEqual(data[elementCount - 1], 128.0, "Last element should be 128");
    }
  });

  it("original TypedArray is alive during inferAsync()", async () => {
    function testInferAsync(value) {
      const inputData = new Float32Array(elementCount).fill(value);
      const tensor = new ov.Tensor(ov.element.f32, reluLargeModel.inputShape, inputData);
      return compiledModel.createInferRequest().inferAsync({ [reluLargeModel.inputName]: tensor });
    }

    const promises = Array.from({ length: iterationCount }, (_, index) =>
      testInferAsync(index + 1),
    );
    if (typeof global.gc === "function") global.gc();
    const results = await Promise.all(promises);
    for (const [index, result] of results.entries()) {
      const data = result["relu_out"].getData();
      assert.strictEqual(data[0], index + 1);
      assert.strictEqual(data[elementCount - 1], index + 1);
    }
  });

  it("Full-cycle tensor converting test", () => {
    function fillInferRequest(inferRequest) {
      // 1. TypedArray → TensorWrap
      const buf = new Float32Array(elementCount).fill(128.0);
      const tensor = new ov.Tensor(ov.element.f32, reluLargeModel.inputShape, buf);
      // 2. TensorWrap → ov::Tensor
      inferRequest.setInputTensor(tensor);
    }

    fillInferRequest(inferRequest);

    // Intermediate execution, where GC collects buffer
    if (typeof global.gc === "function") global.gc();

    // 3. the same ov::Tensor → new TensorWrap
    const sameTensor = inferRequest.getInputTensor();

    // 4. read data from buffer, but it is not available or rewrote
    assert.deepStrictEqual(sameTensor.getData(), new Float32Array(elementCount).fill(128.0));
  });
});
