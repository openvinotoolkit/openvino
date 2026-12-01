#pragma once

#include <optional>
#include <string>

#include "openvino/runtime/itensor.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace ov::npuw::weights {

class LoggingTensor final : public ov::ITensor {
public:
    LoggingTensor(ov::SoPtr<ov::ITensor> tensor, std::string device, std::optional<size_t> source_id);

    void set_shape(ov::Shape shape) override;
    const ov::element::Type& get_element_type() const override;
    const ov::Shape& get_shape() const override;
    size_t get_size() const override;
    size_t get_byte_size() const override;
    const ov::Strides& get_strides() const override;
    void* data() override;
    const void* data() const override;
    void* data_rw() override;
    void* data(const ov::element::Type& type) override;
    const void* data(const ov::element::Type& type) const override;
    void* data_rw(const ov::element::Type& type) override;
    void copy_to(const std::shared_ptr<ov::ITensor>& dst) const override;

private:
    ov::SoPtr<ov::ITensor> m_tensor;
    std::string m_device;
    std::optional<size_t> m_source_id;
};

}  // namespace ov::npuw::weights