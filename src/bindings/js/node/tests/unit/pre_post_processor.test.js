// -*- coding: utf-8 -*-
// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

const { addon: ov } = require("../..");
const assert = require("assert");
const { describe, it, before, beforeEach } = require("node:test");
const { testModels, isModelAvailable } = require("../utils.js");

describe("ov.preprocess.PrePostProcessor tests", () => {
  const { testModelFP32 } = testModels;
  let core = null;
  let model = null;

  before(async () => {
    await isModelAvailable(testModelFP32);
    core = new ov.Core();
  });

  beforeEach(() => {
    model = core.readModelSync(testModelFP32.xml);
  });

  describe("PrePostProcess", () => {
    it("input() ", () => {
      assert.doesNotThrow(() => new ov.preprocess.PrePostProcessor(model).input());
    });

    it("input(size_t input_index)", () => {
      assert.doesNotThrow(() => new ov.preprocess.PrePostProcessor(model).input(0));
    });

    it("input(const std::string& tensor_name)", () => {
      assert.doesNotThrow(() => new ov.preprocess.PrePostProcessor(model).input("data"));
    });

    it("output() ", () => {
      assert.doesNotThrow(() => new ov.preprocess.PrePostProcessor(model).output());
    });

    it("output(size_t output_index)", () => {
      assert.doesNotThrow(() => new ov.preprocess.PrePostProcessor(model).output(0));
    });

    it("output(const std::string& tensor_name)", () => {
      assert.doesNotThrow(() => new ov.preprocess.PrePostProcessor(model).output("fc_out"));
    });

    it("constructor throws for an argument that is not a Model", () => {
      assert.throws(() => new ov.preprocess.PrePostProcessor({}), /expects a Model object/);
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(new ov.Tensor(ov.element.f32, [1])),
        /expects a Model object/,
      );
    });

    it("input()/output() throw for unknown tensor name or out of range index", () => {
      const ppp = new ov.preprocess.PrePostProcessor(model);
      assert.throws(() => ppp.input("nonexistent_input"), /nonexistent_input/);
      assert.throws(() => ppp.input(99), Error);
      assert.throws(() => ppp.input(-1), Error);
      assert.throws(() => ppp.input(2 ** 32), Error);
      assert.throws(() => ppp.input(0.7), Error);
      assert.throws(() => ppp.input(NaN), Error);
      assert.throws(() => ppp.output("nonexistent_output"), /nonexistent_output/);
      assert.throws(() => ppp.output(99), Error);
      assert.throws(() => ppp.output(-1), Error);
      assert.throws(() => ppp.output(2 ** 32), Error);
      assert.throws(() => ppp.output(0.7), Error);
      assert.throws(() => ppp.output(NaN), Error);
    });

    it("build() throws for invalid preprocessing", () => {
      const ppp = new ov.preprocess.PrePostProcessor(model);
      ppp.input().preprocess().resize(ov.preprocess.resizeAlgorithm.RESIZE_LINEAR);
      assert.throws(() => ppp.build(), Error);
    });
  });

  describe("InputInfo", () => {
    it("tensor()", () => {
      assert.doesNotThrow(() => new ov.preprocess.PrePostProcessor(model).input(0).tensor());
    });

    it("preprocess()", () => {
      assert.doesNotThrow(() => new ov.preprocess.PrePostProcessor(model).input(0).preprocess());
    });

    it("model()", () => {
      assert.doesNotThrow(() => new ov.preprocess.PrePostProcessor(model).input(0).model());
    });

    it("tensor(param) throws", () => {
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(model).input(0).tensor(0),
        /Function does not take any parameters./,
      );
    });

    it("preprocess(param) throws", () => {
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(model).input(0).preprocess(0),
        /Function does not take any parameters./,
      );
    });

    it("model(param) throws", () => {
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(model).input(0).model(0),
        /Function does not take any parameters./,
      );
    });

    it("tensor().setElementType()", () => {
      assert.doesNotThrow(() =>
        new ov.preprocess.PrePostProcessor(model).input(0).tensor().setElementType(ov.element.u8),
      );
    });

    it("tensor().setElementType() throws", () => {
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(model).input(0).tensor().setElementType(),
        /Wrong number of parameters./,
      );
    });

    it("tensor().setElementType() throws", () => {
      assert.throws(
        () =>
          new ov.preprocess.PrePostProcessor(model).input(0).tensor().setElementType("invalidType"),
        /Cannot create ov::element::Type/,
      );
    });

    it("tensor().SetShape()", () => {
      assert.doesNotThrow(() =>
        new ov.preprocess.PrePostProcessor(model).input(0).tensor().setShape([1, 10]),
      );
    });

    it("tensor().SetShape() throws", () => {
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(model).input(0).tensor().setShape(),
        /Wrong number of parameters./,
      );
    });

    it("tensor().setLayout()", () => {
      assert.doesNotThrow(() =>
        new ov.preprocess.PrePostProcessor(model).input(0).tensor().setLayout("NHWC"),
      );
    });

    it("tensor().setLayout() throws", () => {
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(model).input(0).tensor().setLayout(),
        /Wrong number of parameters./,
      );
    });

    it("preprocess().resize()", () => {
      assert.doesNotThrow(() =>
        new ov.preprocess.PrePostProcessor(model)
          .input(0)
          .preprocess()
          .resize(ov.preprocess.resizeAlgorithm.RESIZE_LINEAR),
      );
    });

    it("preprocess().resize() throws", () => {
      assert.throws(
        () =>
          new ov.preprocess.PrePostProcessor(model)
            .input(0)
            .preprocess()
            .resize(ov.preprocess.resizeAlgorithm.RESIZE_LINEAR, "extraArg"),
        /Wrong number of parameters./,
      );
    });

    it("preprocess().resize() no arg throws", () => {
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(model).input(0).preprocess().resize(),
        /Wrong number of parameters./,
      );
    });

    it("preprocess().convertElementType()", () => {
      assert.doesNotThrow(() =>
        new ov.preprocess.PrePostProcessor(model)
          .input(0)
          .preprocess()
          .convertElementType(ov.element.f32),
      );
    });

    it("preprocess().convertElementType() accepts a type string", () => {
      assert.doesNotThrow(() =>
        new ov.preprocess.PrePostProcessor(model).input(0).preprocess().convertElementType("f32"),
      );
    });

    it("preprocess().convertElementType() without argument", () => {
      assert.doesNotThrow(() =>
        new ov.preprocess.PrePostProcessor(model).input(0).preprocess().convertElementType(),
      );
    });

    it("preprocess().convertElementType() returns PreProcessSteps for chaining", () => {
      const steps = new ov.preprocess.PrePostProcessor(model).input(0).preprocess();
      assert.strictEqual(steps.convertElementType(ov.element.f32), steps);
    });

    it("preprocess().convertElementType() throws on extra argument", () => {
      assert.throws(
        () =>
          new ov.preprocess.PrePostProcessor(model)
            .input(0)
            .preprocess()
            .convertElementType(ov.element.f32, "extraArg"),
        /Wrong number of parameters./,
      );
    });

    it("preprocess().convertElementType() throws on invalid type", () => {
      assert.throws(
        () =>
          new ov.preprocess.PrePostProcessor(model)
            .input(0)
            .preprocess()
            .convertElementType("invalidType"),
        /Cannot create ov::element::Type/,
      );
    });

    it("preprocess().convertLayout() with a layout string", () => {
      assert.doesNotThrow(() =>
        new ov.preprocess.PrePostProcessor(model).input(0).preprocess().convertLayout("NCHW"),
      );
    });

    it("preprocess().convertLayout() with an array of axes", () => {
      assert.doesNotThrow(() =>
        new ov.preprocess.PrePostProcessor(model).input(0).preprocess().convertLayout([0, 3, 1, 2]),
      );
    });

    it("preprocess().convertLayout() returns PreProcessSteps for chaining", () => {
      const steps = new ov.preprocess.PrePostProcessor(model).input(0).preprocess();
      assert.strictEqual(steps.convertLayout("NCHW"), steps);
    });

    it("preprocess().convertLayout() no arg throws", () => {
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(model).input(0).preprocess().convertLayout(),
        /Wrong number of parameters./,
      );
    });

    it("preprocess().convertLayout() throws on extra argument", () => {
      assert.throws(
        () =>
          new ov.preprocess.PrePostProcessor(model)
            .input(0)
            .preprocess()
            .convertLayout("NCHW", "extraArg"),
        /Wrong number of parameters./,
      );
    });

    it("preprocess().convertLayout() throws on wrong argument type", () => {
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(model).input(0).preprocess().convertLayout(1),
        /Argument must be a layout string or an array of numbers./,
      );
    });

    it("preprocess().convertLayout() throws on non-numeric array", () => {
      assert.throws(
        () =>
          new ov.preprocess.PrePostProcessor(model)
            .input(0)
            .preprocess()
            .convertLayout(["N", "C", "H", "W"]),
        /Passed array must contain only numbers./,
      );
    });

    it("preprocess().convertLayout() throws on axes that are not whole numbers from 0 to N-1", () => {
      const invalidOrders = [
        [1],
        [0, 3.75, 1, 2],
        [NaN, 3, 1, 2],
        [0, Infinity, 1, 2],
        [-1, 3, 1, 2],
        [4294967296, 3, 1, 2],
        [0, 1, 2, 4],
      ];
      for (const order of invalidOrders) {
        assert.throws(
          () =>
            new ov.preprocess.PrePostProcessor(model).input(0).preprocess().convertLayout(order),
          /Axes must be integers from 0 to/,
          `order ${JSON.stringify(order)} should be rejected`,
        );
      }
    });

    it("preprocess().convertLayout() throws on a repeated axis", () => {
      assert.throws(
        () =>
          new ov.preprocess.PrePostProcessor(model)
            .input(0)
            .preprocess()
            .convertLayout([0, 0, 1, 2]),
        /Axis 0 is used more than once./,
      );
    });

    it("preprocess().convertLayout() throws on a typed array", () => {
      assert.throws(
        () =>
          new ov.preprocess.PrePostProcessor(model)
            .input(0)
            .preprocess()
            .convertLayout(new Uint32Array([0, 1, 2, 3, 0, 3, 1, 2]).subarray(4)),
        /Argument must be a layout string or an array of numbers./,
      );
    });

    it("preprocess().convertLayout() throws on invalid layout string", () => {
      assert.throws(() =>
        new ov.preprocess.PrePostProcessor(model)
          .input(0)
          .preprocess()
          .convertLayout("invalidLayout"),
      );
    });

    it("model().setLayout()", () => {
      assert.doesNotThrow(() =>
        new ov.preprocess.PrePostProcessor(model).input(0).model().setLayout("NCHW"),
      );
    });

    it("model().setLayout() throws", () => {
      assert.throws(
        () =>
          new ov.preprocess.PrePostProcessor(model).input(0).model().setLayout("NCHW", "extraArg"),
        /Wrong number of parameters./,
      );
    });

    it("model().setLayout() throws", () => {
      assert.throws(() =>
        new ov.preprocess.PrePostProcessor(model).input(0).model().setLayout("invalidLayout"),
      );
    });
  });

  describe("PreProcessSteps inference results", () => {
    // relu_model: input "data" f32 [1, 3, 32, 32] (NCHW) -> ReLU. For non-negative inputs the
    // output equals the input, so each test can check the exact values the steps produce.
    const { reluModel } = testModels;
    const [N, C, H, W] = [1, 3, 32, 32];
    const size = N * C * H * W;
    let relu = null;

    beforeEach(() => {
      relu = core.readModelSync(reluModel.xml);
    });

    function infer(m, tensor) {
      const compiled = core.compileModelSync(m, "CPU");
      const result = compiled.createInferRequest().infer([tensor]);
      return Array.from(Object.values(result)[0].data);
    }

    function toNHWC(nchw) {
      const nhwc = new nchw.constructor(size);
      for (let c = 0; c < C; c++)
        for (let h = 0; h < H; h++)
          for (let w = 0; w < W; w++) nhwc[(h * W + w) * C + c] = nchw[(c * H + h) * W + w];
      return nhwc;
    }

    // Unique value per element, so any wrong axis order changes the output.
    const f32Nchw = Float32Array.from({ length: size }, (_, i) => i);
    const u8Nchw = Uint8Array.from({ length: size }, (_, i) => (i * 7) % 256);
    // Fractional values: a conversion to i32 truncates them, so the output shows whether it ran.
    const fractionalNchw = Float32Array.from({ length: size }, (_, i) => i + 0.75);
    const truncated = Array.from(fractionalNchw, Math.trunc);

    it("convertElementType(i32) converts the input values", () => {
      // The tensor and the model are both f32, so build() adds no conversion of its own.
      // Only the explicit step converts to i32 (and build() converts back to f32 for the model).
      const ppp = new ov.preprocess.PrePostProcessor(relu);
      ppp.input(0).preprocess().convertElementType(ov.element.i32);
      ppp.build();

      const actual = infer(relu, new ov.Tensor(ov.element.f32, [N, C, H, W], fractionalNchw));
      assert.deepStrictEqual(actual, truncated);
    });

    it("convertElementType('i32') accepts a type string", () => {
      const ppp = new ov.preprocess.PrePostProcessor(relu);
      ppp.input(0).preprocess().convertElementType("i32");
      ppp.build();

      const actual = infer(relu, new ov.Tensor(ov.element.f32, [N, C, H, W], fractionalNchw));
      assert.deepStrictEqual(actual, truncated);
    });

    it("convertElementType() without argument converts to the model's element type", () => {
      // This conversion is the same one build() would add by itself, so the output cannot tell
      // them apart. The test checks that the call is accepted and the result is correct.
      const ppp = new ov.preprocess.PrePostProcessor(relu);
      ppp.input(0).tensor().setElementType(ov.element.u8);
      ppp.input(0).preprocess().convertElementType();
      ppp.build();

      const actual = infer(relu, new ov.Tensor(ov.element.u8, [N, C, H, W], u8Nchw));
      assert.deepStrictEqual(actual, Array.from(u8Nchw));
    });

    it("convertElementType(undefined) behaves like convertElementType()", () => {
      const ppp = new ov.preprocess.PrePostProcessor(relu);
      ppp.input(0).tensor().setElementType(ov.element.u8);
      ppp.input(0).preprocess().convertElementType(undefined);
      ppp.build();

      const actual = infer(relu, new ov.Tensor(ov.element.u8, [N, C, H, W], u8Nchw));
      assert.deepStrictEqual(actual, Array.from(u8Nchw));
    });

    it("without convertElementType, a u8 tensor is rejected by the f32 model", () => {
      assert.throws(() => infer(relu, new ov.Tensor(ov.element.u8, [N, C, H, W], u8Nchw)));
    });

    it("convertLayout('NCHW') transposes NHWC input to NCHW", () => {
      // No model layout is set, so build() adds no transpose of its own.
      const ppp = new ov.preprocess.PrePostProcessor(relu);
      ppp.input(0).tensor().setLayout("NHWC");
      ppp.input(0).preprocess().convertLayout("NCHW");
      ppp.build();

      assert.deepStrictEqual(relu.input(0).getShape(), [N, H, W, C]);
      const actual = infer(relu, new ov.Tensor(ov.element.f32, [N, H, W, C], toNHWC(f32Nchw)));
      assert.deepStrictEqual(actual, Array.from(f32Nchw));
    });

    it("convertLayout([0, 3, 1, 2]) transposes NHWC input to NCHW", () => {
      const ppp = new ov.preprocess.PrePostProcessor(relu);
      ppp.input(0).preprocess().convertLayout([0, 3, 1, 2]);
      ppp.build();

      assert.deepStrictEqual(relu.input(0).getShape(), [N, H, W, C]);
      const actual = infer(relu, new ov.Tensor(ov.element.f32, [N, H, W, C], toNHWC(f32Nchw)));
      assert.deepStrictEqual(actual, Array.from(f32Nchw));
    });

    it("convertElementType() and convertLayout() chain together", () => {
      const ppp = new ov.preprocess.PrePostProcessor(relu);
      ppp.input(0).tensor().setLayout("NHWC");
      ppp.input(0).preprocess().convertElementType(ov.element.i32).convertLayout("NCHW");
      ppp.build();

      assert.deepStrictEqual(relu.input(0).getShape(), [N, H, W, C]);
      const actual = infer(
        relu,
        new ov.Tensor(ov.element.f32, [N, H, W, C], toNHWC(fractionalNchw)),
      );
      assert.deepStrictEqual(actual, truncated);
    });
  });

  describe("OutputInfo", () => {
    it("tensor()", () => {
      assert.doesNotThrow(() => new ov.preprocess.PrePostProcessor(model).output(0).tensor());
    });

    it("tensor(param) throws", () => {
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(model).output(0).tensor(0),
        /Function does not take any parameters./,
      );
    });

    it("tensor().setElementType()", () => {
      assert.doesNotThrow(() =>
        new ov.preprocess.PrePostProcessor(model).output(0).tensor().setElementType(ov.element.u8),
      );
    });

    it("tensor().setElementType() throws", () => {
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(model).output(0).tensor().setElementType(),
        /Wrong number of parameters./,
      );
    });

    it("tensor().setElementType() throws", () => {
      assert.throws(
        () =>
          new ov.preprocess.PrePostProcessor(model)
            .output(0)
            .tensor()
            .setElementType("invalidType"),
        /Cannot create ov::element::Type/,
      );
    });

    it("tensor().setLayout()", () => {
      assert.doesNotThrow(() =>
        new ov.preprocess.PrePostProcessor(model).output(0).tensor().setLayout("NHWC"),
      );
    });

    it("tensor().setLayout() throws", () => {
      assert.throws(
        () => new ov.preprocess.PrePostProcessor(model).output(0).tensor().setLayout(),
        /Wrong number of parameters./,
      );
    });
  });
});
