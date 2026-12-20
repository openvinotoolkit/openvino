Install OpenVINO™ Runtime on Linux From ZYPPER Repository
=========================================================


.. meta::
   :description: Learn how to install OpenVINO™ Runtime on Linux operating
                 system, using the ZYPPER repository.

.. note::

   The native openSUSE RPMs include the C and C++ APIs and code samples.
   On openSUSE Tumbleweed, Leap 16.0, and Leap 16.1, the optional Intel GPU and
   NPU plug-ins are available only on x86-64. Both require compatible hardware
   and drivers. The Intel NPU plug-in requires ``linux-npu-driver``.

   Before installing OpenVINO, see the
   :doc:`System Requirements page <../../../about-openvino/release-notes-openvino/system-requirements>`.

Install OpenVINO Runtime
########################

Step 1: Update the repository
+++++++++++++++++++++++++++++


1. Refresh the repositories configured for your openSUSE release.

   .. code-block:: sh

      sudo zypper refresh


2. Check the available package versions and architectures.

   .. code-block:: sh

      zypper search --details openvino

Step 2: Install OpenVINO Runtime Using the ZYPPER Package Manager
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

Install OpenVINO Runtime
-------------------------

Choose the instructions for the OpenVINO version available in your configured
repositories. Keep the runtime, development files, CPU plug-in, and frontends
on the same version.

**OpenVINO 2026.5.1**

If your repository provides OpenVINO 2026.5.1, install the CPU plug-in for your
architecture. The 2026.5.1 spec uses the ``2651`` library suffix. Its
``openvino-devel`` package requires ``libopenvino_gguf_frontend2651``, which
ZYPPER installs automatically.

On ARM64 (AArch64), run

.. code-block:: sh

   sudo zypper install openvino-devel=2026.5.1 openvino-sample=2026.5.1 \
       openvino-arm-cpu-plugin=2026.5.1

On x86-64, run

.. code-block:: sh

   sudo zypper install openvino-devel=2026.5.1 openvino-sample=2026.5.1 \
       openvino-intel-cpu-plugin=2026.5.1

**OpenVINO 2026.4.0 on openSUSE Leap 16.0 and 16.1**

.. important::

   The 2026.4.0 ARM64 CPU plug-in RPMs require Linux to expose address
   authentication (``HWCAP_PACA``). Without it, ``retaa`` can cause ``SIGILL``
   during device enumeration. In a virtual machine, check this capability
   inside the guest.

The 2026.4.0 CMake export references ``libopenvino_gguf_frontend.so.2026.4.0``
even for ``find_package(OpenVINO REQUIRED COMPONENTS Runtime)``. Install the
matching GGUF frontend explicitly with the CPU plug-in.

On ARM64 with ``HWCAP_PACA``, run

.. code-block:: sh

   sudo zypper install openvino-devel=2026.4.0 openvino-sample=2026.4.0 \
       openvino-arm-cpu-plugin=2026.4.0 libopenvino_gguf_frontend2640=2026.4.0

On x86-64, run

.. code-block:: sh

   sudo zypper install openvino-devel=2026.4.0 openvino-sample=2026.4.0 \
       openvino-intel-cpu-plugin=2026.4.0 libopenvino_gguf_frontend2640=2026.4.0

**Other versions**

.. code-block:: sh

   sudo zypper install openvino-devel openvino-sample

For ARM64 CPU inference, also install the matching ``openvino-arm-cpu-plugin``
if it was not installed automatically.

Check for Installed Packages and Version
-----------------------------------------


Run the following command:

.. code-block:: sh

   zypper se -i openvino

.. note::
   You can additionally install Python API using one of the alternative methods (:doc:`conda <install-openvino-conda>` or :doc:`pip <install-openvino-pip>`).

Congratulations! You've just Installed OpenVINO! For some use cases you may still
need to install additional components. Check the
:doc:`list of additional configurations <./configurations>`
to see if your case needs any of them.

With the ZYPPER distribution, you can build OpenVINO sample files, as explained in the
:doc:`guide for OpenVINO sample applications <../../../get-started/learn-openvino/openvino-samples>`.
For C++ and C, just run the ``build_samples.sh`` script:

.. tab-set::

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: sh

         /usr/share/OpenVINO/samples/cpp/build_samples.sh

   .. tab-item:: C
      :sync: c

      .. code-block:: sh

         /usr/share/OpenVINO/samples/c/build_samples.sh



Uninstalling OpenVINO Runtime
##############################

To uninstall OpenVINO Runtime via ZYPPER, run the following command based on your needs:

.. tab-set::

   .. tab-item:: The Latest Version
      :sync: latest-version

      .. code-block:: sh

         sudo zypper remove *openvino*


   .. tab-item:: A Specific Version
      :sync: specific-version

      .. code-block:: sh

         sudo zypper remove *openvino-<VERSION>.<UPDATE>.<PATCH>*

      For example:

      .. code-block:: sh

         sudo zypper remove *openvino-2026.3.1*




What's Next?
#############

Now that you've installed OpenVINO Runtime, you're ready to run your own machine learning applications!
Learn more about how to integrate a model in OpenVINO applications by trying out the following tutorials:

* Try the :doc:`C++ Quick Start Example <../../../get-started/learn-openvino/openvino-samples/get-started-demos>`
  for step-by-step instructions on building and running a basic image classification C++ application.

  .. image:: https://user-images.githubusercontent.com/36741649/127170593-86976dc3-e5e4-40be-b0a6-206379cd7df5.jpg
     :width: 400

* Visit the :ref:`Samples <code samples>` page for other C++ example applications to get you started with OpenVINO, such as:

  * :doc:`Basic object detection with the Hello Reshape SSD C++ sample <../../../get-started/learn-openvino/openvino-samples/hello-reshape-ssd>`
  * :doc:`Object classification sample <../../../get-started/learn-openvino/openvino-samples/hello-classification>`

You can also try the following things:

* Learn more about :doc:`OpenVINO Workflow <../../../openvino-workflow>`.
* To prepare your models for working with OpenVINO, see :doc:`Model Preparation <../../../openvino-workflow/model-preparation>`.
* See pre-trained deep learning models on `Hugging Face <https://huggingface.co/OpenVINO>`__.
* Learn more about :doc:`Inference with OpenVINO Runtime <../../../openvino-workflow/running-inference>`.
* See sample applications in :doc:`OpenVINO toolkit Samples Overview <../../../get-started/learn-openvino/openvino-samples>`.
* Take a glance at the OpenVINO `product home page <https://software.intel.com/en-us/openvino-toolkit>`__ .




