from typing import Any, Callable, Sequence

import keras
import tensorflow as tf

from keras_rs.src import types
from keras_rs.src.layers.embedding import base_distributed_embedding
from keras_rs.src.layers.embedding import distributed_embedding_config
from keras_rs.src.layers.embedding.tensorflow import config_conversion
from keras_rs.src.utils import keras_utils

FeatureConfig = distributed_embedding_config.FeatureConfig


GRADIENT_TRAP_DUMMY_NAME = "_gradient_trap_dummy"

EmbeddingFeature = tf.tpu.experimental.HardwareFeature.EmbeddingFeature  # pyrefly: ignore[missing-attribute]
EMBEDDING_FEATURE_V2 = EmbeddingFeature.V2
UNSUPPORTED = EmbeddingFeature.UNSUPPORTED


class DistributedEmbedding(base_distributed_embedding.DistributedEmbedding):
    """TensorFlow implementation of the TPU embedding layer."""

    @classmethod
    def _is_tpu_strategy(cls, strategy: tf.distribute.Strategy) -> bool:
        return isinstance(
            strategy,
            (
                tf.distribute.TPUStrategy,
                tf.distribute.experimental.TPUStrategy,  # pyrefly: ignore[missing-attribute]
            ),
        )

    @classmethod
    def has_sparsecores(cls) -> bool:
        strategy = tf.distribute.get_strategy()
        if cls._is_tpu_strategy(strategy):
            tpu_embedding_feature = (
                strategy.extended.tpu_hardware_feature.embedding_feature
            )
            return tpu_embedding_feature == EMBEDDING_FEATURE_V2  # type: ignore[no-any-return]
        return False

    @keras_utils.no_automatic_dependency_tracking
    def _sparsecore_init(
        self,
        feature_configs: dict[str, FeatureConfig],
        table_stacking: str | Sequence[str] | Sequence[Sequence[str]],
    ) -> None:
        strategy = tf.distribute.get_strategy()
        if not self._is_tpu_strategy(strategy):
            raise ValueError(
                "Placement to sparsecore was requested, however, we are not "
                "running under a TPU strategy."
            )

        tpu_embedding_feature = (
            strategy.extended.tpu_hardware_feature.embedding_feature
        )

        tpu_feature_configs, sparse_core_embedding_config = (
            config_conversion.keras_to_tf_tpu_configuration(
                feature_configs,
                table_stacking,
                strategy.num_replicas_in_sync,
            )
        )

        if tpu_embedding_feature == EMBEDDING_FEATURE_V2:
            self._tpu_embedding = tf.tpu.experimental.embedding.TPUEmbeddingV2(
                feature_config=tpu_feature_configs,
                sparse_core_embedding_config=sparse_core_embedding_config,
            )
        elif tpu_embedding_feature == UNSUPPORTED:
            raise ValueError(
                "Placement to sparsecore was requested, however, this TPU does "
                "not support it."
            )
        elif tpu_embedding_feature != UNSUPPORTED:
            raise ValueError(
                f"Unsupported TPU embedding feature: {tpu_embedding_feature}."
            )

        # We need at least one trainable variable for the gradient trap to work.
        # Note that the Python attribute name "_gradient_trap_dummy" should
        # match the name of the variable GRADIENT_TRAP_DUMMY_NAME.
        self._gradient_trap_dummy = self.add_weight(
            name=GRADIENT_TRAP_DUMMY_NAME,
            shape=(1,),
            initializer=tf.zeros_initializer(),
            trainable=True,
            dtype=tf.float32,
        )

    def _sparsecore_build(self) -> None:
        self._tpu_embedding.build()

    def _sparsecore_call(
        self,
        inputs: dict[str, types.Tensor],
        weights: dict[str, types.Tensor] | None = None,
        training: bool = False,
    ) -> dict[str, types.Tensor]:
        del training  # Unused.
        strategy = tf.distribute.get_strategy()
        if not self._is_tpu_strategy(strategy):
            raise RuntimeError(
                "DistributedEmbedding needs to be called under a TPUStrategy "
                "for features placed on the embedding feature but is being "
                f"called under strategy {strategy}. Please use `strategy.run` "
                "when calling this layer."
            )
        if self._tpu_embedding is None:
            raise ValueError(
                "DistributedEmbedding is receiving features to lookup on the "
                "TPU embedding feature but no such feature was configured."
            )
        return self._tpu_embedding_lookup(self._tpu_embedding, inputs, weights)

    def _sparsecore_get_embedding_tables(self) -> dict[str, types.Tensor]:
        tables: dict[str, types.Tensor] = {}
        strategy = tf.distribute.get_strategy()
        if not self._is_tpu_strategy(strategy):
            raise RuntimeError(
                "`DistributedEmbedding.get_embedding_tables` needs to be "
                "called under the TPUStrategy that DistributedEmbedding was "
                f"created with, but is being called under strategy {strategy}. "
                "Please use `with strategy.scope()` when calling "
                "`get_embedding_tables`."
            )

        tpu_hardware = strategy.extended.tpu_hardware_feature
        num_sc_per_device = tpu_hardware.num_embedding_devices_per_chip
        num_shards = strategy.num_replicas_in_sync * num_sc_per_device

        for feature_config in self._placement_to_path_to_feature_config[
            "sparsecore"
        ].values():
            table_name = feature_config.table.name
            if table_name in tables:
                continue

            embedding_dim = feature_config.table.embedding_dim
            table = self._tpu_embedding.embedding_tables[table_name]

            # This table has num_sparse_cores mod shards, so we need to slice,
            # reconcat and reshape.
            table_shards = [
                shard.numpy()[:, :embedding_dim] for shard in table.values
            ]
            full_table = keras.ops.concatenate(table_shards, axis=0)
            full_table = keras.ops.concatenate(
                keras.ops.split(full_table, num_shards, axis=0), axis=1
            )
            full_table = keras.ops.reshape(full_table, [-1, embedding_dim])
            tables[table_name] = full_table[
                : feature_config.table.vocabulary_size, :
            ]

        return tables

    def _tpu_embedding_lookup(
        self,
        tpu_embedding: tf.tpu.experimental.embedding.TPUEmbeddingV2,
        inputs: dict[str, types.Tensor],
        weights: dict[str, types.Tensor] | None = None,
    ) -> dict[str, types.Tensor]:
        @tf.custom_gradient
        def gradient_trap(
            dummy: types.Tensor,
        ) -> tuple[
            list[types.Tensor], Callable[[tuple[types.Tensor]], types.Tensor]
        ]:
            """Register a gradient function for activation."""
            activations, preserved_result = tpu_embedding(inputs, weights)

            def grad(*grad_wrt_activations: types.Tensor) -> types.Tensor:
                """Gradient function."""
                # Since the output were flattened, the gradients are also
                # flattened. Pack them back into the correct nested structure.
                gradients = tf.nest.pack_sequence_as(
                    self._placement_to_path_to_feature_config["sparsecore"],
                    grad_wrt_activations,
                )
                tpu_embedding.apply_gradients(
                    gradients, preserved_outputs=preserved_result
                )
                # This is the gradient for the input variable.
                return tf.zeros_like(dummy)

            # Custom gradient functions don't like nested structures of tensors,
            # so we flatten them here.
            return tf.nest.flatten(activations), grad

        activations_with_trap = gradient_trap(self._gradient_trap_dummy)
        result: dict[str, types.Tensor] = tf.nest.pack_sequence_as(
            self._placement_to_path_to_feature_config["sparsecore"],
            activations_with_trap,
        )
        return result

    def _trackable_children(
        self, save_type: str = "checkpoint", **kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        # Remove dummy variable, we don't want it in checkpoints.
        children: dict[str, Any] = super()._trackable_children(
            save_type, **kwargs
        )
        children.pop(GRADIENT_TRAP_DUMMY_NAME, None)
        return children
