Type alias OVAny
================

.. code-block:: ts

   type OVAny = string | number | boolean;

``OVAny`` is the scalar property value type used in configuration objects and
returned by :doc:`Core.getProperty <../interfaces/Core>` and
:doc:`CompiledModel.getProperty <../interfaces/CompiledModel>`.

.. code-block:: ts

   import { addon: ov } = require("openvino-node");

   const core = new ov.Core();
   const deviceName: ov.OVAny = core.getProperty("CPU", "FULL_DEVICE_NAME");
   console.log(deviceName);

* **Defined in:**
  `addon.ts:26 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L26>`__
