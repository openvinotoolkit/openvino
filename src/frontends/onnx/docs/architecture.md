# ONNX Frontend architecture

The class diagram below shows the structure and relations between the basic classes of ONNX Frontend:

```mermaid
flowchart TB
    fw_model[(ONNX)]
    style fw_model fill:#427cb0

    subgraph frontend [ov::frontend::onnx::FrontEnd]
        direction TB
        load_impl["load_impl"]
        convert["convert"]
        convert_partially["convert_partially"]
        decode["decode"]
        add_extension["add_extension"]
        fe_name["get_name"]
    end

    subgraph input_model [ov::frontend::onnx::InputModel]
        get_place["get_place_by_tensor_name"]
        set_tensor_name["set_name_for_tensor"]
        others["other editing capabilities..."]
        set_pt_shape["set_partial_shape"]
    end

    subgraph extension [ov::Extension]
        so["SOExtension as path to *.so/*.dll"]
        ov::frontend::onnx::ConversionExtension
        ov::frontend::onnx::OpExtension
        others2["others..."]
    end

    graph_iterator[GraphIterator]
    proto([onnx/protobuf libs])
    ov_model[ov::Model]
    ov_model_partial[ov::Model with ONNXFrameworkNodes for operations without a translator]
    ov_model_decoded[ov::Model before the normalization passes of the frontend]
    onnx_name[onnx]
    true_false[true/false]

    fw_model--as stream/as path-->load_impl
    load_impl-->graph_iterator
    graph_iterator--ParseFromIstream-->proto
    proto--ModelProto-->graph_iterator

    graph_iterator-->input_model
    input_model-->convert
    input_model-->convert_partially
    input_model-->decode
    convert-->ov_model
    decode-->ov_model_decoded
    convert_partially-->ov_model_partial
    extension-->add_extension
    fe_name-->onnx_name
```

## See also
 * [OpenVINO ONNX Frontend README](../README.md)
 * [OpenVINO™ README](../../../../README.md)
 * [Developer documentation](../../../../docs/dev/index.md)