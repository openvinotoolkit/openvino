Interface Version
=================

Version information returned by ``ov.getOpenvinoVersion()`` and
:doc:`Core.getVersions <./Core>`.

.. code-block:: ts

   interface Version {
       buildNumber: string;
       description: string;
   }

Properties
#####################

.. rubric:: buildNumber

The build identifier of the runtime or device plugin.

.. rubric:: description

A human-readable description of the runtime or device plugin.

Example
#####################

.. code-block:: ts

   import openvino = require("openvino-node");

   const { addon: ov } = openvino;
   const version: openvino.Version = ov.getOpenvinoVersion();
   console.log(version.buildNumber, version.description);
   const core = new ov.Core();
   const deviceVersion: openvino.Version = core.getVersions("CPU").CPU;
   console.log(deviceVersion.buildNumber, deviceVersion.description);

* **TypeScript source:**
  `addon.ts:36 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L36>`__
