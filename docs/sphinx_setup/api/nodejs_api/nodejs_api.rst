OpenVINO™ Node.js Bindings
==========================

.. meta::
   :description: Explore Node.js API and implementation of its features in Intel®
                 Distribution of OpenVINO™ Toolkit.

.. toctree::
   :maxdepth: 3
   :hidden:

   addon <./addon>

Use OpenVINO JavaScript API for your Node.js application.

Usage
#####################

1. Install the **openvino-node** package:

   .. code-block::

      npm install openvino-node

2. Use the **openvino-node** package:

   .. code-block::

      const { addon: ov } = require('openvino-node');


Build From Sources
#####################

For more details, refer to the
`OpenVINO™ JavaScript API Developer Documentation
<https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/docs/README.md#openvino-node-package-developer-documentation>`__



API Reference
#####################

The :doc:`addon reference <./addon>` describes the API contract defined by the
package's TypeScript declarations:

- :doc:`Core <./openvino-node/interfaces/Core>` reads, compiles, and imports models.
- :doc:`Model <./openvino-node/interfaces/Model>` exposes model ports, operations,
  and reshaping.
- :doc:`InferRequest <./openvino-node/interfaces/InferRequest>` supports synchronous
  and asynchronous inference.
- :doc:`AsyncInferQueue <./openvino-node/interfaces/AsyncInferQueue>` manages a pool
  of inference requests with callbacks.
- :doc:`Tensor <./openvino-node/interfaces/Tensor>` provides numeric and string data,
  reshaping, and copying.
- :doc:`PrePostProcessor <./openvino-node/interfaces/PrePostProcessor>` configures
  input and output processing.
- :doc:`Version <./openvino-node/interfaces/Version>` describes the runtime and
  device plugin versions.

For documentation build instructions, including how the Node.js reference is
included, see the `documentation build guide
<https://github.com/openvinotoolkit/openvino/blob/master/docs/documentation_build_instructions.md#nodejs-api-documentation>`__.


Additional Resources
#####################

- `OpenVINO™ Node.js Bindings Examples of Usage <https://github.com/openvinotoolkit/openvino/blob/master/samples/js/node/README.md>`__
- `OpenVINO™ Core Components <https://github.com/openvinotoolkit/openvino/blob/master/src/README.md>`__
- `OpenVINO™ Python API <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/python/README.md>`__
- `OpenVINO™ Other Bindings <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/README.md>`__