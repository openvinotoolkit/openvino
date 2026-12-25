# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

#
# clip paddle model generator
#
import numpy as np
from save_model import saveModel
import sys

def clip(name: str, x, min, max):
    import paddle
    paddle.enable_static()

    with paddle.static.program_guard(paddle.static.Program(), paddle.static.Program()):
        node_x = paddle.static.data(name='x', shape=x.shape, dtype='float32')
        if paddle.__version__ >= '2.0.0':
            out = paddle.clip(node_x, min=min, max=max)
        else:
            out = paddle.fluid.layers.clip(node_x, min=min, max=max)

        cpu = paddle.static.cpu_places(1)
        exe = paddle.static.Executor(cpu[0])
        # startup program will call initializer to initialize the parameters.
        exe.run(paddle.static.default_startup_program())

        outs = exe.run(
            feed={'x': x},
            fetch_list=[out])

        saveModel(name, exe, feed_vars=[node_x], fetchlist=[out], inputs=[x], outputs=[outs[0]], target_dir=sys.argv[1])

    return outs[0]


def clip_with_tensor_bounds(name, tensor_min, tensor_max):
    import paddle

    paddle.enable_static()
    with paddle.static.program_guard(paddle.static.Program(), paddle.static.Program()):
        x = np.array([[-5., -1., 0.5], [2., 4., 10.]], dtype=np.float32)
        node_x = paddle.static.data(name='x', shape=x.shape, dtype='float32')
        inputs = [x]
        feed_vars = [node_x]
        bounds = []
        for port, use_tensor, value in [('lower', tensor_min, -2.), ('upper', tensor_max, 3.)]:
            if use_tensor:
                bound = paddle.static.data(name=port, shape=[1], dtype='float32')
                feed_vars.append(bound)
                inputs.append(np.array([value], dtype=np.float32))
            else:
                bound = value
            bounds.append(bound)
        out = paddle.clip(node_x, min=bounds[0], max=bounds[1])
        exe = paddle.static.Executor(paddle.CPUPlace())
        exe.run(paddle.static.default_startup_program())
        actual = exe.run(feed=dict(zip([v.name for v in feed_vars], inputs)), fetch_list=[out])
        saveModel(name, exe, feed_vars=feed_vars, fetchlist=[out], inputs=inputs,
                  outputs=[actual[0]], target_dir=sys.argv[1])


def main():
    data = np.random.random([2, 3, 4]).astype('float32')
    min = 0
    max = 0.8

    clip("clip", data, min, max)
    clip_with_tensor_bounds("clip_tensor_min_max", True, True)
    clip_with_tensor_bounds("clip_tensor_min", True, False)
    clip_with_tensor_bounds("clip_tensor_max", False, True)


if __name__ == "__main__":
    main()
