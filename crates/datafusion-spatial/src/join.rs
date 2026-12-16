//! A spatial join.
//!
//! DataFusion has no equality key for `ST_Intersects(a.geom, b.geom)`, so it plans a
//! [`NestedLoopJoinExec`]: every row of one side against every row of the other. The box verdict
//! makes one pair cheap, but the pair count is the product of the two row counts.
//!
//! [`SpatialJoinExec`] replaces that. It buckets the build side into a bounding box grid, then
//! probes the grid with each row of the other side. Only the rows of the cells that overlap
//! reach the exact test.
//!
//! # How it runs
//!
//! The join has two inputs:
//!
//! - The **build side** is the left child. The operator collects it whole, as one partition,
//!   and puts it in an index.
//! - The **probe side** is the right child. It streams batch by batch, in all its partitions at
//!   the same time.
//!
//! The rule makes the smaller input the build side. Row counts decide when both inputs state
//! them. Otherwise the bytes of the scanned files decide. See `build_on_right`.
//!
//! ## Step 1: build the index, once for all partitions
//!
//! The first output partition that runs starts one shared future. Every other partition awaits
//! the same future, so the build side is read only once. A DataFusion file scan gives its files
//! to whichever stream asks first. A build side read once per partition would be split between
//! the partitions, and matches would be lost.
//!
//! The future does three things:
//!
//! 1. It collects the build batches and joins them into one batch.
//! 2. It computes the bounding box of each geometry.
//! 3. It builds a [`BboxGrid`] over those boxes.
//!
//! The grid divides the extent of all boxes into a square of cells, with about one cell per row.
//! Each row id goes into every cell that its box covers, so a large polygon can be in many cells.
//! The ids are in two flat arrays: `starts[c]..starts[c + 1]` gives the ids of cell `c`. A row
//! with an empty box, such as a null geometry, goes into no cell, because it matches nothing.
//!
//! ## Step 2: probe, in each partition
//!
//! Each probe batch goes through `join_one_batch`:
//!
//! 1. Compute the bounding box of each probe geometry.
//! 2. Ask the grid for the build rows in the cells that the probe box overlaps. A build row can
//!    be in several cells, and [`Candidates`] removes the repeats.
//! 3. Test each candidate pair on its boxes with [`Predicate::bbox_verdict`]. When the boxes
//!    decide, the pair needs no geometry work. For `ST_Intersects`, boxes that do not overlap
//!    prove the pair false.
//! 4. When the boxes cannot decide, read both geometries with [`GeometryReader`] and run the
//!    exact test, [`Predicate::evaluate`]. The probe geometry is read once per row and serves
//!    all its candidates.
//! 5. Keep the argument order of the query. `ST_Contains(a, b)` is not `ST_Contains(b, a)`, and
//!    the build side can be either argument after the rule swaps the inputs.
//! 6. Add each match to two lists of row indices. Arrow's `take` then gathers the columns of both
//!    sides, and the projection of the replaced join applies after that. The batch states its
//!    row count, because a join under `count(*)` keeps no column.
//!
//! ## Cost and limits
//!
//! - A nested loop tests every pair: 200 regions and 385,000 points are 77 million pairs. The
//!   grid tests only the rows of the cells that each probe box touches.
//! - The build side must fit in memory. It does not spill.
//! - Skewed data, with most rows in a few cells, makes each probe return many candidates. The
//!   answer stays correct, and the cost moves toward the nested loop.
//! - The operator reports no metrics.
//!
//! # How to install it
//!
//! The rule is not on by default, because it rewrites physical plans. Add it when you build the
//! session:
//!
//! ```no_run
//! use datafusion_spatial::datafusion::execution::session_state::SessionStateBuilder;
//! use datafusion_spatial::datafusion::prelude::SessionContext;
//!
//! let state = SessionStateBuilder::new()
//!     .with_default_features()
//!     .with_physical_optimizer_rule(datafusion_spatial::join::spatial_join_rule())
//!     .build();
//! let ctx = SessionContext::new_with_state(state);
//! datafusion_spatial::register_all(&ctx);
//! ```
//!
//! # What it rewrites, and what it leaves alone
//!
//! The rule is deliberately narrow. It rewrites a nested loop join only when every one of these
//! holds. Anything else keeps the plan DataFusion chose.
//!
//! - The join is `INNER`.
//! - The whole join filter is one spatial predicate, with no `AND` and no other term.
//! - Both arguments are plain columns, the first from the left input and the second from the
//!   right.
//! - Both columns carry a GeoArrow extension type.
//! - Disjoint boxes prove the predicate false. That rules out `ST_Disjoint`, where two separate
//!   boxes prove it *true* and a grid would drop the matches.

use std::any::Any;
use std::fmt;
use std::sync::{Arc, Mutex};

use datafusion::arrow::array::{ArrayRef, RecordBatch, RecordBatchOptions, UInt32Array};
use datafusion::arrow::compute::{concat_batches, take};
use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion};
use datafusion::common::{exec_err, internal_err, DataFusionError, JoinSide, JoinType, Result};
use datafusion::config::ConfigOptions;
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::joins::NestedLoopJoinExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    collect, DisplayAs, DisplayFormatType, Distribution, ExecutionPlan, ExecutionPlanProperties,
    PlanProperties, SendableRecordBatchStream, StatisticsArgs, StatisticsContext,
};
use datafusion_spatial_kernels::bbox::{fill_bboxes, Bbox};
use datafusion_spatial_kernels::index::{BboxGrid, Candidates};
use datafusion_spatial_kernels::materialize::GeometryReader;
use datafusion_spatial_kernels::predicate::Predicate;
use futures::future::{BoxFuture, Shared};
use futures::{FutureExt, StreamExt, TryFutureExt, TryStreamExt};
use geoarrow_array::GeoArrowArray;
use geoarrow_schema::GeoArrowType;

/// The rule that swaps a nested loop join for a spatial join.
pub fn spatial_join_rule() -> Arc<dyn PhysicalOptimizerRule + Send + Sync> {
    Arc::new(SpatialJoinRule)
}

/// True when disjoint boxes prove this predicate false.
///
/// The grid only returns rows whose box overlaps the probe box. A predicate that can be true for
/// two separate boxes would lose matches, so it must keep the nested loop.
fn grid_is_safe(predicate: Predicate) -> bool {
    let left = Bbox {
        minx: 0.0,
        miny: 0.0,
        maxx: 1.0,
        maxy: 1.0,
    };
    let right = Bbox {
        minx: 10.0,
        miny: 10.0,
        maxx: 11.0,
        maxy: 11.0,
    };
    predicate.bbox_verdict(&left, &right) == Some(false)
}

/// Match a spatial predicate UDF by its registered name.
fn predicate_of(name: &str) -> Option<Predicate> {
    Predicate::ALL.into_iter().find(|p| p.sql_name() == name)
}

#[derive(Debug)]
struct SpatialJoinRule;

impl PhysicalOptimizerRule for SpatialJoinRule {
    fn name(&self) -> &str {
        "spatial_join"
    }

    fn schema_check(&self) -> bool {
        true
    }

    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|node| {
            match rewrite(&node) {
                Some(replacement) => Ok(Transformed::yes(replacement)),
                // Not a shape we handle. Keep the plan DataFusion chose.
                None => Ok(Transformed::no(node)),
            }
        })
        .data()
    }
}

/// Downcast a plan node. `ExecutionPlan` is a subtrait of [`Any`], so the cast goes through a
/// trait upcast.
fn downcast_plan<T: 'static>(node: &Arc<dyn ExecutionPlan>) -> Option<&T> {
    (node.as_ref() as &dyn Any).downcast_ref::<T>()
}

/// Downcast a physical expression. `PhysicalExpr` is a subtrait of [`Any`] too.
fn downcast_expr<T: 'static>(expr: &Arc<dyn PhysicalExpr>) -> Option<&T> {
    (expr.as_ref() as &dyn Any).downcast_ref::<T>()
}

/// Try to read a nested loop join as a spatial join.
fn rewrite(node: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
    let join = downcast_plan::<NestedLoopJoinExec>(node)?;
    if *join.join_type() != JoinType::Inner {
        return None;
    }

    let filter = join.filter()?;
    let call = downcast_expr::<ScalarFunctionExpr>(filter.expression())?;
    let predicate = predicate_of(call.fun().name())?;
    if !grid_is_safe(predicate) {
        return None;
    }

    // Both arguments must be plain columns of the intermediate filter schema.
    let [first, second] = call.args() else {
        return None;
    };
    let first = downcast_expr::<Column>(first)?;
    let second = downcast_expr::<Column>(second)?;

    // Map the two arguments back onto the inputs. DataFusion may have swapped the sides, so the
    // first argument can come from either. Record which, because `ST_Contains` is not symmetric.
    let indices = filter.column_indices();
    let first = indices.get(first.index())?;
    let second = indices.get(second.index())?;
    let (left, right, first_is_left) = match (first.side, second.side) {
        (JoinSide::Left, JoinSide::Right) => (first, second, true),
        (JoinSide::Right, JoinSide::Left) => (second, first, false),
        // Both arguments from one side is not a join condition we can index.
        _ => return None,
    };

    // Both columns must really be geometry, or the exact test has nothing to read.
    let left_input = join.left();
    let right_input = join.right();
    GeoArrowType::from_arrow_field(left_input.schema().field(left.index)).ok()?;
    GeoArrowType::from_arrow_field(right_input.schema().field(right.index)).ok()?;

    let projection = join.projection().as_ref().map(|p| p.to_vec());
    if !build_on_right(left_input, right_input) {
        return Some(Arc::new(SpatialJoinExec::new(
            Arc::clone(left_input),
            Arc::clone(right_input),
            left.index,
            right.index,
            predicate,
            first_is_left,
            projection,
            join.schema(),
        )));
    }

    // Build on the right input. The operator emits the build fields first, so a projection maps
    // the fields back to the order of the join it replaces.
    let left_fields = left_input.schema().fields().len();
    let right_fields = right_input.schema().fields().len();
    let original = match projection {
        Some(indices) => indices,
        None => (0..left_fields + right_fields).collect(),
    };
    let mut swapped = Vec::with_capacity(original.len());
    for index in original {
        if index < left_fields {
            swapped.push(index + right_fields);
        } else {
            swapped.push(index - left_fields);
        }
    }
    Some(Arc::new(SpatialJoinExec::new(
        Arc::clone(right_input),
        Arc::clone(left_input),
        right.index,
        left.index,
        predicate,
        !first_is_left,
        Some(swapped),
        join.schema(),
    )))
}

/// True when the right input is the better build side.
///
/// The build side is collected whole, and the probe side streams in parallel. So the smaller
/// input should build. Row counts decide when both inputs state them. Otherwise the bytes of the
/// files the inputs scan decide, because a scan without statistics still lists its files. When
/// neither is known for both inputs, the join keeps the order DataFusion chose.
fn build_on_right(left: &Arc<dyn ExecutionPlan>, right: &Arc<dyn ExecutionPlan>) -> bool {
    if let (Some(left_rows), Some(right_rows)) = (estimated_rows(left), estimated_rows(right)) {
        return right_rows < left_rows;
    }
    if let (Some(left_bytes), Some(right_bytes)) = (scanned_bytes(left), scanned_bytes(right)) {
        return right_bytes < left_bytes;
    }
    false
}

/// The row count the plan states, exact or estimated.
fn estimated_rows(plan: &Arc<dyn ExecutionPlan>) -> Option<usize> {
    let statistics = StatisticsContext::new()
        .compute(plan.as_ref(), &StatisticsArgs::new())
        .ok()?;
    statistics.num_rows.get_value().copied()
}

/// The bytes of every file that the scans under `plan` read. `None` when a leaf is not a file
/// scan, because its size is then unknown.
fn scanned_bytes(plan: &Arc<dyn ExecutionPlan>) -> Option<u64> {
    let children = plan.children();
    if children.is_empty() {
        let source = downcast_plan::<DataSourceExec>(plan)?;
        let config =
            (source.data_source().as_ref() as &dyn Any).downcast_ref::<FileScanConfig>()?;
        let mut bytes = 0u64;
        for group in &config.file_groups {
            for file in group.iter() {
                bytes += match &file.range {
                    Some(range) => u64::try_from(range.end - range.start).unwrap_or(0),
                    None => file.object_meta.size,
                };
            }
        }
        return Some(bytes);
    }
    let mut bytes = 0u64;
    for child in children {
        bytes += scanned_bytes(child)?;
    }
    Some(bytes)
}

/// An inner join driven by a bounding box grid over the left input.
#[derive(Debug)]
pub struct SpatialJoinExec {
    /// The build side. Collected in full before the probe starts.
    left: Arc<dyn ExecutionPlan>,
    /// The probe side. Streamed.
    right: Arc<dyn ExecutionPlan>,
    left_column: usize,
    right_column: usize,
    predicate: Predicate,
    /// True when the first predicate argument comes from the left input.
    first_is_left: bool,
    /// Column indices into the left fields followed by the right fields, when the join it
    /// replaced carried its own projection.
    projection: Option<Vec<usize>>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    /// The build side, collected once and shared by every output partition.
    ///
    /// A scan can hand its files to whichever stream asks first. Collecting it once per
    /// partition would split the build side between the partitions and lose matches.
    build: Arc<Mutex<Option<SharedBuild>>>,
}

/// The collected build side, as a future every partition can await.
type SharedBuild =
    Shared<BoxFuture<'static, std::result::Result<Arc<BuildSide>, Arc<DataFusionError>>>>;

impl SpatialJoinExec {
    /// Build the operator. `schema` must be the schema the join it replaces produced.
    // Two inputs, two columns, a predicate, an argument order, a projection and a schema. Every
    // one of them is needed to reproduce the join this replaces.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        left_column: usize,
        right_column: usize,
        predicate: Predicate,
        first_is_left: bool,
        projection: Option<Vec<usize>>,
        schema: SchemaRef,
    ) -> Self {
        // Output rows follow the probe side, so the partitioning does too. No ordering survives a
        // join, so the equivalence set starts empty.
        let properties = PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            right.output_partitioning().clone(),
            EmissionType::Incremental,
            Boundedness::Bounded,
        );
        Self {
            left,
            right,
            left_column,
            right_column,
            predicate,
            first_is_left,
            projection,
            schema,
            properties: Arc::new(properties),
            build: Arc::new(Mutex::new(None)),
        }
    }

    /// The build side future. The first partition to ask starts it, and the others share it.
    fn build_side(&self, context: Arc<TaskContext>) -> Result<SharedBuild> {
        let mut slot = self
            .build
            .lock()
            .map_err(|_| DataFusionError::Internal("SpatialJoinExec build lock poisoned".into()))?;
        if let Some(shared) = slot.as_ref() {
            return Ok(shared.clone());
        }
        let left = Arc::clone(&self.left);
        let column = self.left_column;
        let shared = async move {
            let collected = collect(Arc::clone(&left), context).await?;
            Ok(Arc::new(BuildSide::new(&left.schema(), collected, column)?))
        }
        .map_err(Arc::new)
        .boxed()
        .shared();
        *slot = Some(shared.clone());
        Ok(shared)
    }
}

impl DisplayAs for SpatialJoinExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "SpatialJoinExec: predicate={}, left_column={}, right_column={}",
            self.predicate.function_name(),
            self.left_column,
            self.right_column
        )
    }
}

impl ExecutionPlan for SpatialJoinExec {
    fn name(&self) -> &str {
        "SpatialJoinExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.left, &self.right]
    }

    /// The predicate is a kernel, not a physical expression, so the node owns no expressions.
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    /// The build side is read whole, on every partition, so it must arrive undivided.
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![
            Distribution::SinglePartition,
            Distribution::UnspecifiedDistribution,
        ]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [left, right] = children.as_slice() else {
            return internal_err!("SpatialJoinExec needs exactly two children");
        };
        Ok(Arc::new(SpatialJoinExec::new(
            Arc::clone(left),
            Arc::clone(right),
            self.left_column,
            self.right_column,
            self.predicate,
            self.first_is_left,
            self.projection.clone(),
            Arc::clone(&self.schema),
        )))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let build_side = self.build_side(Arc::clone(&context))?;
        let right = Arc::clone(&self.right);
        let schema = Arc::clone(&self.schema);
        let right_column = self.right_column;
        let predicate = self.predicate;
        let first_is_left = self.first_is_left;
        let projection = self.projection.clone();

        let batches = futures::stream::once(async move {
            // The build side is read once, in full, for all partitions. Everything after this
            // step streams.
            let build = build_side.await.map_err(DataFusionError::Shared)?;
            let probe = right.execute(partition, context)?;
            let out = Arc::clone(&schema);

            Ok::<_, datafusion::error::DataFusionError>(probe.map(move |batch| {
                join_one_batch(
                    &build,
                    &batch?,
                    right_column,
                    predicate,
                    first_is_left,
                    projection.as_deref(),
                    &out,
                )
            }))
        })
        .try_flatten();

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            batches,
        )))
    }
}

/// The collected build side, with its boxes and its grid.
struct BuildSide {
    batch: RecordBatch,
    boxes: Vec<Bbox>,
    grid: BboxGrid,
    geometry: Arc<dyn GeoArrowArray>,
}

impl BuildSide {
    fn new(schema: &SchemaRef, batches: Vec<RecordBatch>, column: usize) -> Result<Self> {
        let batch = concat_batches(schema, &batches)?;
        let geometry = geometry_column(&batch, column)?;
        let mut boxes = Vec::new();
        fill_bboxes(geometry.as_ref(), &mut boxes)
            .map_err(|err| datafusion::error::DataFusionError::External(Box::new(err)))?;
        let grid = BboxGrid::build(&boxes);
        Ok(Self {
            batch,
            boxes,
            grid,
            geometry,
        })
    }
}

/// Read one column of a batch as a GeoArrow array.
fn geometry_column(batch: &RecordBatch, column: usize) -> Result<Arc<dyn GeoArrowArray>> {
    let field = batch.schema_ref().field(column).clone();
    geoarrow_array::array::from_arrow_array(batch.column(column).as_ref(), &field)
        .map_err(|err| datafusion::error::DataFusionError::External(Box::new(err)))
}

/// Probe the grid with every row of one batch and emit the matched pairs.
#[allow(clippy::too_many_arguments)]
fn join_one_batch(
    build: &BuildSide,
    probe: &RecordBatch,
    probe_column: usize,
    predicate: Predicate,
    first_is_left: bool,
    projection: Option<&[usize]>,
    schema: &SchemaRef,
) -> Result<RecordBatch> {
    let probe_geometry = geometry_column(probe, probe_column)?;
    let to_df = |err: geoarrow_schema::error::GeoArrowError| {
        datafusion::error::DataFusionError::External(Box::new(err))
    };

    let mut probe_boxes = Vec::new();
    fill_bboxes(probe_geometry.as_ref(), &mut probe_boxes).map_err(to_df)?;

    let mut build_reader = GeometryReader::new(build.geometry.as_ref()).map_err(to_df)?;
    let mut probe_reader = GeometryReader::new(probe_geometry.as_ref()).map_err(to_df)?;
    let mut candidates = Candidates::new(build.batch.num_rows());

    let mut build_rows: Vec<u32> = Vec::new();
    let mut probe_rows: Vec<u32> = Vec::new();

    // The row number is the probe-side output index as well as a box subscript, so the range loop
    // is the honest form here.
    #[allow(clippy::needless_range_loop)]
    for row in 0..probe.num_rows() {
        let probe_box = probe_boxes[row];
        if probe_box.is_empty() {
            continue;
        }
        build.grid.query(&probe_box, &mut candidates);
        if candidates.ids().is_empty() {
            continue;
        }

        // The probe geometry is built once for the row, then shared by every candidate.
        let Some(probe_geom) = probe_reader.read(row).map_err(to_df)? else {
            continue;
        };
        for &id in candidates.ids() {
            let build_box = &build.boxes[id as usize];
            // The predicate reads its arguments in the query's order, which may be the reverse of
            // the plan's build and probe order.
            let (first_box, second_box) = if first_is_left {
                (build_box, &probe_box)
            } else {
                (&probe_box, build_box)
            };
            if let Some(answer) = predicate.bbox_verdict(first_box, second_box) {
                if answer {
                    build_rows.push(id);
                    probe_rows.push(row as u32);
                }
                continue;
            }
            let Some(build_geom) = build_reader.read(id as usize).map_err(to_df)? else {
                continue;
            };
            let (first, second) = if first_is_left {
                (build_geom, probe_geom)
            } else {
                (probe_geom, build_geom)
            };
            if predicate.evaluate(first, second) {
                build_rows.push(id);
                probe_rows.push(row as u32);
            }
        }
    }

    let build_take = UInt32Array::from(build_rows);
    let probe_take = UInt32Array::from(probe_rows);
    let mut joined: Vec<ArrayRef> =
        Vec::with_capacity(build.batch.num_columns() + probe.num_columns());
    for column in build.batch.columns() {
        joined.push(take(column.as_ref(), &build_take, None)?);
    }
    for column in probe.columns() {
        joined.push(take(column.as_ref(), &probe_take, None)?);
    }

    // The join this replaced may have carried its own projection over those columns.
    let columns: Vec<ArrayRef> = match projection {
        Some(indices) => indices
            .iter()
            .map(|&index| Arc::clone(&joined[index]))
            .collect(),
        None => joined,
    };

    if columns.len() != schema.fields().len() {
        return exec_err!(
            "SpatialJoinExec built {} columns for a {} column schema",
            columns.len(),
            schema.fields().len()
        );
    }
    // A join under `count(*)` keeps no column, so the batch states its row count.
    let options = RecordBatchOptions::new().with_row_count(Some(probe_take.len()));
    Ok(RecordBatch::try_new_with_options(
        Arc::clone(schema),
        columns,
        &options,
    )?)
}

/// The output schema of an inner join: the left fields, then the right fields.
///
/// Exposed so a caller can build the operator without a nested loop join to copy from.
pub fn inner_join_schema(left: &Schema, right: &Schema) -> SchemaRef {
    let mut fields = left.fields().to_vec();
    fields.extend(right.fields().iter().cloned());
    Arc::new(Schema::new(fields))
}
