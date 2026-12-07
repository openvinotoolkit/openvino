// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/runtime/threading/cpu_streams_executor.hpp"

#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "intel_gpu/runtime/lru_cache.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"

#include <atomic>
#include <list>
#include <string>
#include <vector>
#include <memory>
#include <mutex>
#include <map>
#include <optional>
#include <utility>
#include <set>

namespace cldnn {

struct topology;
struct program_node;
class layout_optimizer;
class pass_manager;
class alias_analysis;
class storage_graph;
class exec_axis;
struct alias_validation_report;
struct inplace_conflict_report;
class base_pass;
class program_wrapper;
class kernels_cache;
class tensor_conversion;
class ICompilationContext;
using tensor_conversion_key = std::pair<data_types, data_types>;


// UIA-3a-i: one network output as seen by the host. `endpoint_id` is the stable external name (Result / primitiveIDs); `target_id` + `target_port`
// is where the data really is. They are equal with port 0 until an output reorder is extracted from behind a multi-output producer.
struct output_endpoint {
    primitive_id endpoint_id;
    primitive_id target_id;
    uint16_t target_port = 0;
};

struct program {
    using ptr = std::shared_ptr<program>;
    using cptr = std::shared_ptr<const program>;
    friend class calculate_prior_boxes;             // to be removed when possible
    friend class graph_initializations;             // to be removed when possible
    friend class prepare_padding;                   // to be removed when possible
    friend class propagate_constants;               // to be removed when possible
    friend class pre_replace_deconv;                // to be removed when possible
    friend class prepare_primitive_fusing;          // to be removed when possible
    friend class prepare_quantization;              // to be removed when possible
    friend class reorder_inputs;                    // to be removed when possible
    friend class remove_redundant_reorders;         // to be removed when possible
    friend class post_optimize_weights;             // to be removed when possible
    friend class refreeze_onednn_inplace_post_ops;  // Phase 1a: publishes the inplace_conflict_report
    friend class prepare_primitive_fusing_through;  // to be removed when possible
    friend class reorder_transfer;                  // to be removed when possible
    friend class fuse_constant_transposes;          // to be removed when possible
    friend class program_wrapper;                   // this class is intended to extend the interface of program for
                                                    // the usage within tests_core_internal project only
public:
    struct nodes_ordering {
    public:
        using list_of_nodes = std::list<program_node *>;
        using const_iterator = list_of_nodes::const_iterator;
        using const_reverse_iterator = list_of_nodes::const_reverse_iterator;
        using node_iterator = list_of_nodes::iterator;
        using node_reverse_iterator = list_of_nodes::reverse_iterator;
        const_iterator begin() const { return _processing_order.begin(); }
        const_iterator end() const { return _processing_order.end(); }
        const_reverse_iterator rbegin() const { return _processing_order.rbegin(); }
        const_reverse_iterator rend() const { return _processing_order.rend(); }

        void calc_processing_order_visit(program_node* node);
        void calc_processing_order(program& p);
        int32_t get_processing_number(program_node* node) const {
            return get_processing_number(get_processing_iterator(*node));
        }
        int32_t get_processing_number(node_iterator iter) const {
            return 1 + (int32_t)std::distance(_processing_order.begin(), const_iterator(iter));
        }
        void calculate_BFS_processing_order();
        size_t size() { return _processing_order.size(); }
        bool is_correct() const;

        node_iterator get_processing_iterator(program_node& node) const { return processing_order_iterators.at(&node); }
        void clear() {
            processing_order_iterators.clear();
            _processing_order.clear();
        }

        void insert(program_node* key_node, program_node* node) {
            node_iterator _where = processing_order_iterators.at(key_node);
            processing_order_iterators[node] = _processing_order.insert(_where, node);
        }

        void insert_next(program_node* key_node, program_node* node) {
            node_iterator _where = std::next(processing_order_iterators.at(key_node));
            processing_order_iterators[node] = _processing_order.insert(_where, node);
        }

        void erase(program_node* key_node) {
            node_iterator i = processing_order_iterators.at(key_node);
            processing_order_iterators.erase(key_node);
            _processing_order.erase(i);
        }

        void save(cldnn::BinaryOutputBuffer& ob) const;
        void load(cldnn::BinaryInputBuffer& ib, program& p);

    private:
        list_of_nodes _processing_order;
        std::map<program_node*, node_iterator> processing_order_iterators;
    };

    template <class T>
    struct single_element_container {
        explicit single_element_container(T& t) : elem(&t) {}
        constexpr size_t size() const { return 1; }
        single_element_container begin() const { return single_element_container(elem); }
        single_element_container end() const { return single_element_container(nullptr); }
        single_element_container& operator++() {
            elem = nullptr;
            return *this;
        }
        bool operator!=(single_element_container const& sec) { return elem != sec.elem; }

        T operator*() { return *elem; }

    private:
        explicit single_element_container(T* t) : elem(t) {}

        T* elem;
    };

    using primitives_info = std::vector<primitive_info>;
    using graph_optimizer_info = std::vector<std::pair<std::string, primitives_info>>;
    using optimized_info = std::pair<primitive_id, std::vector<primitive_id>>;

    program(engine& engine_ref,
            topology const& topology,
            const ExecutionConfig& config,
            std::shared_ptr<ov::threading::IStreamsExecutor> task_executor,
            std::shared_ptr<ICompilationContext> compilation_context,
            bool is_internal = false,
            bool no_optimizations = false,
            bool is_body_program = false);

    program(engine& engine_ref,
            std::set<std::shared_ptr<program_node>> const& nodes,
            const ExecutionConfig& config,
            std::shared_ptr<ov::threading::IStreamsExecutor> task_executor,
            bool is_internal,
            std::optional<std::map<primitive_type_id, bool>> onednn_impls = std::nullopt);

    explicit program(engine& engine,
                const ExecutionConfig& config = {});
    ~program();
    engine& get_engine() const { return _engine; }
    const ExecutionConfig& get_config() const { return _config; }
    std::shared_ptr<ov::threading::IStreamsExecutor> get_task_executor() const { return _task_executor; }
    std::list<program_node*>& get_inputs() {
        return inputs;
    }  // ToDo: redesign trim to ouptut pass to make it const as_well as get_engine and get options
    std::vector<program_node*>& get_outputs() {
        return outputs;
    }  // ToDo: redesign reorder-inputs pass to make it const as_well as get_engine and get options
    // UIA-3a-i: the single source of truth for host-visible outputs. Nodes that are marked as output but have no endpoint (e.g. built by hand or loaded from
    // an old path) get an implicit {id, id, 0}; endpoints whose target no longer exists are dropped.
    const std::vector<output_endpoint>& get_output_endpoints() const { return _output_endpoints; }
    std::vector<output_endpoint> get_effective_output_endpoints() const;
    bool is_body_program() const { return _is_body_program; }
    bool can_be_optimized() const { return _can_be_optimized; }
    bool is_internal_program() const { return is_internal; }
    // Phase 0.5a: alias classes of the compiled graph; built once in prepare_memory_dependencies (nullptr before it, and when it is skipped).
    const alias_analysis* get_alias_analysis() const { return _alias_analysis.get(); }
    // UIA-2a: unified port-level storage classes and cached execution axis; built once at the end of post_optimize_graph and rebuilt in program::load().
    const storage_graph* get_storage_graph() const { return _storage_graph.get(); }
    const exec_axis* get_exec_axis() const { return _exec_axis.get(); }
    void set_exec_axis(std::unique_ptr<exec_axis> axis);
    void set_storage_graph(std::unique_ptr<storage_graph> sg);
    void set_inplace_conflict_report(std::unique_ptr<inplace_conflict_report> rep);
    bool has_resolved_inplace_conflicts() const noexcept { return _has_resolved_inplace_conflicts; }
    void mark_resolved_inplace_conflicts() noexcept { _has_resolved_inplace_conflicts = true; }
    void increment_inplace_analysis_exception_count() noexcept { ++m_inplace_analysis_exception_count; }
    uint64_t get_inplace_analysis_exception_count() const noexcept { return m_inplace_analysis_exception_count; }
    void set_inplace_conflict_fault_for_test(bool inject, bool force_release_fallback = false) const noexcept {
        m_force_release_exception_fallback_for_test = force_release_fallback;
        m_inject_inplace_conflict_fault.store(inject);
    }
    bool take_inplace_conflict_fault_for_test(bool* force_release_fallback = nullptr) const noexcept {
        const bool v = m_inject_inplace_conflict_fault.exchange(false);
        if (force_release_fallback != nullptr) {
            *force_release_fallback = v && m_force_release_exception_fallback_for_test;
        }
        if (v) {
            m_force_release_exception_fallback_for_test = false;
        }
        return v;
    }
    // Phase 0.5b: shadow validation report (report only). nullptr when enable_alias_shadow_validation is off or prepare_memory_dependencies did not run.
    const alias_validation_report* get_alias_validation_report() const { return _alias_validation_report.get(); }
    // Phase 1a: record of the last resolve_inplace_conflicts run (counters / log; nullptr before post_optimize_graph ran the pass).
    const inplace_conflict_report* get_inplace_conflict_report() const { return _inplace_conflict_report.get(); }
    const nodes_ordering& get_processing_order() const;
    nodes_ordering& get_processing_order();
    const std::vector<primitive_id>& get_allocating_order(bool forced_update = false);
    uint32_t get_prog_id() const {
        return prog_id;
    }
    stream& get_stream() { return *_stream; }
    stream::ptr get_stream_ptr() const { return _stream; }
    const stream& get_stream() const { return *_stream; }
    const std::list<primitive_id>& get_optimized_out() const { return optimized_out; }
    const std::list<optimized_info>& get_optimized() const { return optimized; }
    bool has_node(const primitive_id& prim) const { return nodes_map.contains(prim); }
    program_node& get_node(primitive_id const& id);
    program_node const& get_node(primitive_id const& id) const;
    std::shared_ptr<program_node> get_node_ptr(const primitive_id& prim) { return nodes_map.at(prim); }
    std::shared_ptr<program_node> get_node_ptr(const primitive_id& prim) const { return nodes_map.at(prim); }
    void set_state_initializers(const std::string& variable_id, const primitive_id& id);
    bool has_state_initializers(const std::string& variable_id, const primitive_id& id);
    bool contains_state(const std::string& variable_id);
    const std::vector<primitive_id>& get_initializers(const std::string& variable_id) { return state_initializers.at(variable_id); }
    const std::map<std::string, std::vector<primitive_id>>& get_state_initializers() const { return state_initializers; }

    // returns already existing program_node for given primitive 'prim' (lookup in 'nodes_map')
    // if it was previously created, otherwise creates and then returns program_node
    program_node& get_or_create(std::shared_ptr<primitive> prim);

    // Inserts given program_node 'node' as an intermediate node between 'next' and it's
    //  dependency at 'prev_idx' index.
    void add_intermediate(program_node& node,
                          program_node& next,
                          size_t prev_idx,
                          bool connect_int_node_with_old_dep = true,
                          bool move_usrs_of_prev_to_node = false);

    // Gets or creates program_node for given primitive 'prim' and inserts it as an intermediate
    // node between 'next' and it's dependency at 'prev_idx' index.
    void add_intermediate(std::shared_ptr<primitive> prim,
                          program_node& next,
                          size_t prev_idx,
                          bool connect_int_node_with_old_dep = true,
                          bool move_usrs_of_prev_to_node = false);

    // Inserts given program_node 'node' as an intermediate node between 'next' and it's
    //  dependency prev
    void add_intermediate(program_node& node,
                          program_node& next,
                          program_node& prev,
                          bool connect_int_node_with_old_dep = true,
                          bool move_usrs_of_prev_to_node = false);

    static void add_connection(program_node& prev, program_node& next, int32_t port_idx = -1);

    // removes a node from the graph and deletes it afterwards,
    // prereq: node cannot be marked as output and has to have exactly one dependency
    // returns if 'node' has been extracted and removed successfully
    bool extract_and_remove(program_node& node);

    bool extract(program_node& node);
    // UIA-3a-i: re-point the endpoints that targeted `from_target_id` at `port` of `to`.
    void retarget_output_endpoints(const primitive_id& from_target_id, program_node& to, int32_t port);

    bool move_node(program_node& node,
                   program_node& new_prev,
                   program_node& new_next);

    // Fuses two nodes into fused_node and removes peer_node from graph
    void fuse_nodes(program_node& fused_node,
                    program_node& peer_node,
                    std::map<primitive_id, std::vector<std::pair<primitive_id, size_t>>>* fusing_history);

    // returns if 'node' has been removed
    bool remove_if_dangling(program_node& node);

    static void mark_if_constant(program_node& node);
    // mark if the node is in data flow assuming that all dependencies are marked properly
    static void mark_if_data_flow(program_node& node);
    void mark_if_gemm_data_flow();
    // Reverses connection - user becomes dependency.

    void remove_nodes(std::vector<program_node*>& to_remove);
    void dump_program(const char* stage, bool with_full_info) const;

    const primitives_info& get_primitives_info() const;
    static data_types get_inference_precision(const program_node& node);
    std::string get_implementation_info(const primitive_id& id) const;
    const graph_optimizer_info& get_optimizer_passes_info() const;
    void save_pass_info(std::string pass_name);

    void add_optimized_primitive_info(primitive_id optimized_primitive_id, std::vector<primitive_id> replaced_with_ids = {});

    uint32_t get_id() const { return prog_id; }

    static ptr build_program(engine& engine,
                             const topology& topology,
                             const ExecutionConfig& config,
                             bool is_internal = false,
                             bool no_optimizations = false,
                             bool is_body_program = false);
    static ptr build_program(engine& engine,
                             const topology& topology,
                             const ExecutionConfig& config,
                             std::shared_ptr<ov::threading::IStreamsExecutor> task_executor,
                             bool is_internal = false,
                             bool no_optimizations = false,
                             bool is_body_program = false);
    static ptr build_program(engine& engine,
                             const topology& topology,
                             const ExecutionConfig& config,
                             std::shared_ptr<ov::threading::IStreamsExecutor> task_executor,
                             std::shared_ptr<ICompilationContext> compilation_context,
                             bool is_internal = false,
                             bool no_optimizations = false,
                             bool is_body_program = false);
    static ptr build_program(engine& engine,
                             const std::set<std::shared_ptr<program_node>>& nodes,
                             const ExecutionConfig& config,
                             std::shared_ptr<ov::threading::IStreamsExecutor> task_executor,
                             bool is_internal,
                             std::optional<std::map<primitive_type_id, bool>> onednn_impls = std::nullopt);
    static void init_primitives();
    kernels_cache& get_kernels_cache() const;
    std::shared_ptr<tensor_conversion> get_tensor_conversion(bool create_if_not_exist = true) const;
    void prepare_tensor_conversions(const std::vector<tensor_conversion_key>& keys);

    // returns {-1, -1} if it failed to estimate by allocating given batch size
    std::pair<int64_t/*const alloc*/, int64_t/*general alloc*/> get_estimated_device_mem_usage();

    using ImplementationsCache = cldnn::LruCacheThreadSafe<kernel_impl_params, std::shared_ptr<primitive_impl>, kernel_impl_params::Hasher>;

    ImplementationsCache& get_implementations_cache() const { return *_impls_cache; }
    // Primitive types that ever had a static impl added to the implementations cache (entries may be evicted later,
    // the type stays). A cache lookup for any other type cannot hit.
    void add_static_impl_type(primitive_type_id type) {
        std::lock_guard<std::mutex> lock(_static_impl_types_mutex);
        _static_impl_types.insert(type);
    }
    bool has_static_impl_type(primitive_type_id type) const {
        std::lock_guard<std::mutex> lock(_static_impl_types_mutex);
        return _static_impl_types.contains(type);
    }
    ICompilationContext& get_compilation_context() const { return *_compilation_context; }
    std::shared_ptr<ICompilationContext> get_compilation_context_ptr() const { return _compilation_context; }
    void cancel_compilation_context();

    static std::shared_ptr<ov::threading::IStreamsExecutor> make_task_executor(const ExecutionConfig& config);
    static std::shared_ptr<ICompilationContext> make_compilation_context(const ExecutionConfig& config);

    void save(cldnn::BinaryOutputBuffer& ob) const;
    void load(cldnn::BinaryInputBuffer& ib, std::shared_ptr<const ov::Model> model_ptr = nullptr,
              std::shared_ptr<ov::intel_gpu::GpuWeightlessCacheMap> cache_attr_map = nullptr);

    bool is_loaded_from_cache() const { return _loaded_from_cache; }

    bool is_new_shape_infer() const { return new_shape_infer; }
    layout_optimizer& get_layout_optimizer() const { return *_layout_optimizer; }

    uint32_t allocate_unique_id() { return static_cast<uint32_t>(_next_unique_id++); }
    void assign_missing_unique_ids();

private:
    uint32_t prog_id = 0;
    size_t _next_unique_id = 1;
    engine& _engine;
    stream::ptr _stream;
    // TODO: Consider moving it to engine
    std::unique_ptr<kernels_cache> _kernels_cache;
    mutable std::shared_ptr<tensor_conversion> _tensor_conversion;
    mutable std::mutex _tensor_conversion_mutex;
    ExecutionConfig _config;
    std::shared_ptr<ov::threading::IStreamsExecutor> _task_executor = nullptr;
    std::list<program_node*> inputs;
    std::vector<program_node*> outputs;
    std::vector<output_endpoint> _output_endpoints;
    nodes_ordering processing_order;
    std::vector<primitive_id> allocating_order;
    std::unique_ptr<pass_manager> pm;
    std::unique_ptr<exec_axis> _exec_axis;
    std::unique_ptr<storage_graph> _storage_graph;
    std::unique_ptr<alias_analysis> _alias_analysis;
    std::unique_ptr<alias_validation_report> _alias_validation_report;
    std::unique_ptr<inplace_conflict_report> _inplace_conflict_report;
    bool _has_resolved_inplace_conflicts = false;
    uint64_t m_inplace_analysis_exception_count = 0;
    mutable std::atomic<bool> m_inject_inplace_conflict_fault{false};
    mutable bool m_force_release_exception_fallback_for_test = false;
    std::unique_ptr<layout_optimizer> _layout_optimizer;
    bool is_internal = false;
    // Forced oneDNN impls optimization attribute
    std::optional<std::map<primitive_type_id, bool>> _onednn_impls;
    bool _is_body_program = false;
    // if subgraph can be optimized if it consists of only inputs and corresponding outputs
    bool _can_be_optimized;
    std::unique_ptr<ImplementationsCache> _impls_cache;
    mutable std::mutex _static_impl_types_mutex;
    std::set<primitive_type_id> _static_impl_types;
    std::shared_ptr<ICompilationContext> _compilation_context;
    bool _loaded_from_cache = false;

    bool new_shape_infer = false;

    std::map<primitive_id, std::shared_ptr<program_node>> nodes_map;
    std::list<primitive_id> optimized_out;

    std::list<optimized_info> optimized;
    primitives_info prim_info;
    graph_optimizer_info optimizer_passes_info;

    std::map<std::string, std::vector<primitive_id>> state_initializers;

    primitives_info get_current_stage_info() const;
    /*
    ** High-level functions, in order of usage
    */
    /* build nodes internal structure based on topology */
    void prepare_nodes(topology const& topology);
    /* build nodes internal structure based on the subset of nodes of other program  (used in propagate_constants) */
    void prepare_nodes(std::set<std::shared_ptr<program_node>> const& nodes);
    void add_node_dependencies(program_node* node_ptr);
    void copy_node_dependencies(program_node* dest, program_node* src);
    void build_program(bool is_internal);
    void init_graph();
    void set_options();
    void set_layout_optimizer_attributes(layout_optimizer& lo);

    void apply_opt_pass(base_pass& pass);

    template <class Pass, typename... Args>
    typename std::enable_if<std::is_base_of<base_pass, Pass>::value &&
                            std::is_constructible<Pass, Args...>::value>::type
    apply_opt_pass(Args&&... args) {
        auto pass = Pass(std::forward<Args>(args)...);
        apply_opt_pass(pass);
    }

    void run_graph_compilation();
    void pre_optimize_graph(bool is_internal);
    void post_optimize_graph(bool is_internal);
    void transfer_memory_to_device();

    /*
    ** Analysis functions
    */
    // TODO: Remove once we will get full support for input/output padding in all primitive implementations.
    bool analyze_output_size_handling_need();

    /*
    ** Optimization functions
    */
    void apply_needed_padding(program_node& node, program_node& prev_node, const padding& needed_padding);

    /*
    ** Memory pool functions
    */
    void prepare_memory_dependencies();
    std::string get_memory_dependencies_string() const;

    /*
    ** Utilities
    */
    void add_split_outputs();
    // mark if the node is constant assuming that all dependencies are marked properly
    static void reverse_connection(program_node& dep_node, program_node& user_node);

    static void remove_connection(program_node& prev, program_node& next);

    static void remove_all_connections(program_node& node);

    void rename(program_node& node, primitive_id const& new_id);
    void swap_names(program_node& node1, program_node& node2);
    static void replace_all_usages(program_node& old_node, program_node& new_node, bool remove_if_dangling = true);
    static void replace_all_usages(program_node& old_node, std::pair<program_node*, int32_t> new_node, bool remove_if_dangling = true);

    // old_node - node which will be replaced
    // new_node - node which will replace the old one
    void replace(program_node& old_node, program_node& new_node);

    void init_program();
};

}  // namespace cldnn
