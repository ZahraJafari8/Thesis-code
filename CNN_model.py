import json
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    Dense,
    Flatten,
    Activation,
    Dropout,
    Add,
    LayerNormalization,
    MultiHeadAttention,
)
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping

from input_validator import validate_settings
from CNN_data_preparation_grouped import input_format_prep
from metrics_RUL_predictions_tagged import test_montecarlo_output


# ============================================================
# 1. Settings
# ============================================================

with open("settings.json", "r") as settings_file:
    settings = json.load(settings_file)

train_model = bool(settings["training"])
test_model = bool(settings["testing"])

dropout_rate = float(settings["dropout_rate"])
sensors_to_use = settings["sensors_to_use"]
batch_size = int(settings["batch_size"])
epochs = int(settings["no_epochs"])
window_size = int(settings["window_size"])
test_runs = int(settings["no_test_runs"])
flight_cycles = settings["plot_rul_flight_cycles"]

attention_mode = settings.get("attention_mode", "dual_attn")
resume_from_checkpoint = bool(settings.get("resume_from_checkpoint", False))
attn_key_dim = int(settings.get("attn_key_dim", 10))
attn_num_heads = int(settings.get("attn_num_heads", 1))
attn_dropout = float(settings.get("attn_dropout", 0.0))

# Dynamic Sensor-Time Gating configuration
dynamic_gate_kernel = tuple(
    int(v) for v in settings.get("dynamic_gate_kernel", [1, 3])
)
validation_fraction = float(settings.get("validation_fraction", 0.2))
experiment_seed = int(settings.get("experiment_seed", 42))
reduce_lr_patience = int(settings.get("reduce_lr_patience", 10))
early_stopping_patience = int(settings.get("early_stopping_patience", 40))


# ============================================================
# 2. Validation and utility functions
# ============================================================

VALID_ATTENTION_MODES = {
    "baseline",
    "sensor_gating",
    "temporal_gating",
    "dual_gating",
    "sensor_attn",
    "temporal_attn",
    "dual_attn",
    "dynamic_gating",
}


def validate_experiment_settings():
    if attention_mode not in VALID_ATTENTION_MODES:
        raise ValueError(
            f"Invalid attention_mode={attention_mode!r}. "
            f"Choose one of {sorted(VALID_ATTENTION_MODES)}."
        )
    if attn_num_heads < 1:
        raise ValueError("attn_num_heads must be at least 1.")
    if attn_key_dim < 1:
        raise ValueError("attn_key_dim must be at least 1.")
    if not 0.0 <= attn_dropout < 1.0:
        raise ValueError("attn_dropout must be in [0, 1).")
    if len(dynamic_gate_kernel) != 2:
        raise ValueError("dynamic_gate_kernel must contain exactly two values.")
    kernel_h, kernel_w = dynamic_gate_kernel
    if kernel_h < 1 or kernel_h % 2==0:
        raise ValueError("Dynamic Gating temporal kernel width must be a positive odd number.")
    if kernel_w < 1 or kernel_w % 2 == 0:
        raise ValueError("Dynamic Gating temporal kernel width must be a positive odd number.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if batch_size < 1 or epochs < 1 or window_size < 1:
        raise ValueError("batch_size, no_epochs, and window_size must be positive.")
    if reduce_lr_patience < 1 or early_stopping_patience < 1:
        raise ValueError("Callback patience values must be positive.")


def value_tag(value):
    """Create a filesystem-safe tag from a numeric setting."""
    return str(value).replace("-", "m").replace(".", "p")


def make_model_name(data_subset):

    model_name = (
        f"{data_subset}_sim_mc_dropout_{attention_mode}"
        f"_h{attn_num_heads}_k{attn_key_dim}"
        f"_ad{value_tag(attn_dropout)}"
        f"_dr{value_tag(dropout_rate)}"
        f"_w{window_size}_s{len(sensors_to_use)}"
    )

    # Add kernel size to the experiment name for Dynamic Gating.
    if attention_mode == "dynamic_gating":
        kh, kw = dynamic_gate_kernel
        model_name += f"_dgk{kh}x{kw}"

    return model_name


def split_by_engine(samples, targets, engine_ids, val_fraction, seed):
    """Split windows by engine ID so one engine cannot appear in both sets."""
    samples = np.asarray(samples, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    engine_ids = np.asarray(engine_ids)

    if not (len(samples) == len(targets) == len(engine_ids)):
        raise ValueError(
            "Samples, targets, and engine IDs must have the same number of rows."
        )

    unique_engines = np.unique(engine_ids)
    if len(unique_engines) < 2:
        raise ValueError(
            "At least two engines are required for an engine-wise train/validation split."
        )

    rng = np.random.RandomState(seed)
    shuffled_engines = unique_engines.copy()
    rng.shuffle(shuffled_engines)

    n_val_engines = max(1, int(round(len(unique_engines) * val_fraction)))
    n_val_engines = min(n_val_engines, len(unique_engines) - 1)
    val_engines = shuffled_engines[:n_val_engines]

    val_mask = np.isin(engine_ids, val_engines)
    train_mask = ~val_mask

    if not np.any(train_mask) or not np.any(val_mask):
        raise RuntimeError("The engine-wise split produced an empty partition.")

    train_engines = np.unique(engine_ids[train_mask])
    validation_engines = np.unique(engine_ids[val_mask])
    overlap = np.intersect1d(train_engines, validation_engines)
    if len(overlap):
        raise RuntimeError(f"Engine leakage detected: {overlap.tolist()}")

    return (
        samples[train_mask],
        targets[train_mask],
        samples[val_mask],
        targets[val_mask],
        train_engines,
        validation_engines,
    )


def load_meta(meta_path):
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as file:
        return json.load(file)


def atomic_write_json(path, payload):
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(
        prefix="meta_",
        suffix=".tmp",
        dir=directory,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


class LatestCheckpointAndMeta(tf.keras.callbacks.Callback):
    """Save the latest completed epoch and callback state for reliable resuming."""

    def __init__(
        self,
        latest_path,
        meta_path,
        experiment_config,
        reduce_lr_callback,
        early_stopping_callback,
        initial_best_val_loss=None,
        initial_best_epoch=0,
    ):
        super().__init__()
        self.latest_path = latest_path
        self.meta_path = meta_path
        self.experiment_config = experiment_config
        self.reduce_lr_callback = reduce_lr_callback
        self.early_stopping_callback = early_stopping_callback
        self.best_val_loss = (
            float(initial_best_val_loss)
            if initial_best_val_loss is not None
            else float("inf")
        )
        self.best_epoch = int(initial_best_epoch)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current_val_loss = logs.get("val_loss")
        if current_val_loss is None:
            raise RuntimeError(
                "val_loss is missing. The latest checkpoint cannot be tracked."
            )

        current_val_loss = float(current_val_loss)
        if current_val_loss < self.best_val_loss:
            self.best_val_loss = current_val_loss
            self.best_epoch = int(epoch) + 1

        # Persist the complete model, including optimizer state, after each
        # completed epoch. A temporary file reduces the risk of a partial file.
        root, _ = os.path.splitext(self.latest_path)
        temporary_model_path = root + ".tmp.keras"
        try:
            self.model.save(temporary_model_path, include_optimizer=True)
            os.replace(temporary_model_path, self.latest_path)
        except Exception:
            if os.path.exists(temporary_model_path):
                os.remove(temporary_model_path)
            raise

        callback_state = {
            "reduce_lr_best": float(self.reduce_lr_callback.best),
            "reduce_lr_wait": int(self.reduce_lr_callback.wait),
            "reduce_lr_cooldown_counter": int(
                self.reduce_lr_callback.cooldown_counter
            ),
            "early_stopping_best": float(self.early_stopping_callback.best),
            "early_stopping_wait": int(self.early_stopping_callback.wait),
        }

        meta = {
            "last_epoch": int(epoch) + 1,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "experiment_config": self.experiment_config,
            "callback_state": callback_state,
        }
        atomic_write_json(self.meta_path, meta)


def plot_statistics(history, initial_epoch=0):
    train_loss = history.history.get("loss", [])
    train_mae = history.history.get("mae", [])
    val_loss = history.history.get("val_loss", [])
    val_mae = history.history.get("val_mae", [])

    if not train_loss:
        return

    epoch_range = range(initial_epoch + 1, initial_epoch + len(train_loss) + 1)

    plt.figure("Training and Validation Loss")
    plt.plot(epoch_range, train_loss, label="Training Loss")
    if val_loss:
        plt.plot(epoch_range, val_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure("Training and Validation MAE")
    plt.plot(epoch_range, train_mae, label="Training MAE")
    if val_mae:
        plt.plot(epoch_range, val_mae, label="Validation MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# 3. Monte Carlo Dropout
# ============================================================

class MCDropout(Dropout):
    """Keep dropout active during training and inference."""

    def call(self, inputs, training=None):
        return super().call(inputs, training=True)


# ============================================================
# 4. Gating layers for controlled comparison with Self-Attention
# ============================================================

@tf.keras.utils.register_keras_serializable(package="RUL")
class SensorGating(tf.keras.layers.Layer):
    """Input-dependent sensor-wise feature gating (not Q-K-V self-attention)."""

    def __init__(self, sensor_count, **kwargs):
        super().__init__(**kwargs)
        self.sensor_count = int(sensor_count)
        hidden_units = max(1, self.sensor_count // 2)
        self.dense1 = Dense(hidden_units, activation="relu")
        self.dense2 = Dense(self.sensor_count, activation="sigmoid")

    def call(self, inputs):
        descriptor = tf.reduce_mean(inputs, axis=[2, 3])
        weights = self.dense2(self.dense1(descriptor))
        weights = tf.reshape(weights, [-1, self.sensor_count, 1, 1])
        return inputs * weights

    def get_config(self):
        config = super().get_config()
        config.update({"sensor_count": self.sensor_count})
        return config


@tf.keras.utils.register_keras_serializable(package="RUL")
class TemporalGating(tf.keras.layers.Layer):
    """Input-dependent temporal feature gating (not Q-K-V self-attention)."""

    def __init__(self, time_steps, **kwargs):
        super().__init__(**kwargs)
        self.time_steps = int(time_steps)
        hidden_units = max(1, self.time_steps // 2)
        self.dense1 = Dense(hidden_units, activation="relu")
        self.dense2 = Dense(self.time_steps, activation="sigmoid")

    def call(self, inputs):
        descriptor = tf.reduce_mean(inputs, axis=[1, 3])
        weights = self.dense2(self.dense1(descriptor))
        weights = tf.reshape(weights, [-1, 1, self.time_steps, 1])
        return inputs * weights

    def get_config(self):
        config = super().get_config()
        config.update({"time_steps": self.time_steps})
        return config

# ============================================================
# 5. CNN with configurable Gating and Self-Attention ablations
# ============================================================

@tf.keras.utils.register_keras_serializable(package="RUL")
class DynamicSensorTimeGating(tf.keras.layers.Layer):
    """
    Input-dependent gating for each sensor-time position.

    Generates a separate gating coefficient for every
    sensor and time position in the input window.
    """

    def __init__(self, kernel_size=(1, 3), **kwargs):
        super().__init__(**kwargs)

        self.kernel_size = tuple(int(v) for v in kernel_size)

        if len(self.kernel_size) != 2:
            raise ValueError("kernel_size must have two dimensions.")
        if any(k < 1 or k % 2 == 0 for k in self.kernel_size):
            raise ValueError(
                "Both kernel dimensions must be positive odd numbers.")

        self.gate_conv = tf.keras.layers.Conv2D(
            filters=1,
            kernel_size=self.kernel_size,
            padding="same",
            activation="sigmoid",
            name="joint_gate_map"
        )

    def build(self, input_shape):
        self.gate_conv.build(input_shape)
        super().build(input_shape)

    def call(self, inputs):

        # Generate one weight for each sensor-time position.
        gate_weights = self.gate_conv(inputs)

        # Apply the weights to the input features.
        return inputs * gate_weights

    def get_config(self):
        config = super().get_config()

        config.update({
            "kernel_size": list(self.kernel_size)
        })

        return config
# ============================================================
# 5. CNN with configurable Gating and Self-Attention ablations
# ============================================================

def build_model(mode="dual_attn"):
    if mode not in VALID_ATTENTION_MODES:
        raise ValueError(
            f"Invalid attention mode {mode!r}; expected {sorted(VALID_ATTENTION_MODES)}."
        )

    use_sensor_gating = mode in {"sensor_gating", "dual_gating"}
    use_temporal_gating = mode in {"temporal_gating", "dual_gating"}
    use_sensor_attn = mode in {"sensor_attn", "dual_attn"}
    use_temporal_attn = mode in {"temporal_attn", "dual_attn"}
    use_dynamic_gating = mode == "dynamic_gating"

    inputs = Input(
        shape=(len(sensors_to_use), window_size, 1),
        name="sensor_time_input",
    )

    # CNN Layer 1 (no dropout, matching the original implementation)
    x = Conv2D(
        10, (1, 10), padding="same",
        kernel_initializer="glorot_normal", name="conv1",
    )(inputs)
    x = Activation("tanh", name="activation1")(x)

    # CNN Layer 2
    x = Conv2D(
        10, (1, 10), padding="same",
        kernel_initializer="glorot_normal", name="conv2",
    )(x)
    x = Activation("tanh", name="activation2")(x)
    x = MCDropout(dropout_rate, name="mc_dropout2")(x)

    # CNN Layer 3
    x = Conv2D(
        10, (1, 10), padding="same",
        kernel_initializer="glorot_normal", name="conv3",
    )(x)
    x = Activation("tanh", name="activation3")(x)
    x = MCDropout(dropout_rate, name="mc_dropout3")(x)

    # CNN Layer 4
    x = Conv2D(
        10, (1, 10), padding="same",
        kernel_initializer="glorot_normal", name="conv4",
    )(x)
    x = Activation("tanh", name="activation4")(x)
    x = MCDropout(dropout_rate, name="mc_dropout4")(x)

    # Dynamic joint sensor-time gating
    if use_dynamic_gating:
        x = DynamicSensorTimeGating(kernel_size=dynamic_gate_kernel, name="dynamic_sensor_time_gating")(x)
    # Sensor-wise Gating: input-dependent sigmoid weights for each sensor.
    if use_sensor_gating:
        x = SensorGating(
            sensor_count=len(sensors_to_use),
            name="sensor_gating",
        )(x)

    # Temporal Gating: input-dependent sigmoid weights for each time step.
    if use_temporal_gating:
        x = TemporalGating(
            time_steps=window_size,
            name="temporal_gating",
        )(x)

    # Sensor Self-Attention: axis 1 is the sensor axis (14 sensors).
    if use_sensor_attn:
        sensor_output = MultiHeadAttention(
            num_heads=attn_num_heads,
            key_dim=attn_key_dim,
            dropout=attn_dropout,
            attention_axes=(1,),
            name="sensor_self_attention",
        )(query=x, key=x, value=x)
        x = Add(name="sensor_residual")([x, sensor_output])
        x = LayerNormalization(
            epsilon=1e-6,
            name="sensor_layer_norm",
        )(x)

    # Temporal Self-Attention: axis 2 is the time axis (30 time steps).
    if use_temporal_attn:
        temporal_output = MultiHeadAttention(
            num_heads=attn_num_heads,
            key_dim=attn_key_dim,
            dropout=attn_dropout,
            attention_axes=(2,),
            name="temporal_self_attention",
        )(query=x, key=x, value=x)
        x = Add(name="temporal_residual")([x, temporal_output])
        x = LayerNormalization(
            epsilon=1e-6,
            name="temporal_layer_norm",
        )(x)

    # CNN Layer 5
    x = Conv2D(
        1, (1, 3), padding="same",
        kernel_initializer="glorot_normal", name="conv5",
    )(x)
    x = Activation("tanh", name="activation5")(x)
    x = MCDropout(dropout_rate, name="mc_dropout5")(x)

    # Flatten and Dense head
    x = Flatten(name="flatten")(x)
    x = MCDropout(dropout_rate, name="mc_dropout_flatten")(x)

    x = Dense(
        100,
        activation="tanh",
        kernel_initializer="glorot_normal",
        name="dense100",
    )(x)
    x = MCDropout(dropout_rate, name="mc_dropout_dense")(x)

    outputs = Dense(
        1,
        activation="relu",
        kernel_initializer="glorot_normal",
        name="rul_output",
    )(x)

    return tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name=f"CNN_MC_Dropout_{mode}",
    )


# ============================================================
# 6. Main training/testing procedure
# ============================================================

def main():
    validate_settings(settings)
    validate_experiment_settings()

    if train_model == test_model:
        raise ValueError(
            "Exactly one of settings['training'] and settings['testing'] must be True."
        )

    np.random.seed(experiment_seed)
    tf.random.set_seed(experiment_seed)

    weights_dir = "./weights"
    os.makedirs(weights_dir, exist_ok=True)

    for subset_number in settings["c-mapss_subfolders"]:
        data_subset = f"FD00{subset_number}"
        model_name = make_model_name(data_subset)

        best_path = os.path.join(weights_dir, f"{model_name}_best.keras")
        latest_path = os.path.join(weights_dir, f"{model_name}_latest.keras")
        meta_path = os.path.join(weights_dir, f"{model_name}_meta.json")

        print(f"\nInitialising {model_name}...\n")

        all_sensors = settings["all_sensors"]
        skipped_sensors = [s for s in all_sensors if s not in sensors_to_use]

        if train_model:
            prepared_data = input_format_prep(
                data_subset,
                window_size,
                skipped_sensors,
                return_engine_ids=True,
            )
            raw_samples, raw_targets, engine_ids = prepared_data

            raw_samples = np.asarray(raw_samples, dtype=np.float32)
            raw_targets = np.asarray(raw_targets, dtype=np.float32)
            engine_ids = np.asarray(engine_ids)

            # The preparation module returns (samples, sensors, time),
            # matching the original repository's (14, 30) input convention.
            samples = np.expand_dims(raw_samples, axis=-1)
            expected_shape = (len(sensors_to_use), window_size, 1)
            if samples.shape[1:] != expected_shape:
                raise ValueError(
                    f"Unexpected training input shape {samples.shape}; "
                    f"expected (samples, {expected_shape})."
                )

            (
                x_train,
                y_train,
                x_val,
                y_val,
                train_engine_ids,
                val_engine_ids,
            ) = split_by_engine(
                samples,
                raw_targets,
                engine_ids,
                val_fraction=validation_fraction,
                seed=experiment_seed,
            )

            print("Dataset:", data_subset)
            print("Full input shape:", samples.shape)
            print("Training shape:", x_train.shape)
            print("Validation shape:", x_val.shape)
            print("Training engines:", len(train_engine_ids))
            print("Validation engines:", len(val_engine_ids))
            print("Engine overlap:", np.intersect1d(train_engine_ids, val_engine_ids))

            experiment_config = {
                "subset": data_subset,
                "attention_mode": attention_mode,
                "dynamic_gate_kernel": (
                    list(dynamic_gate_kernel)
                    if attention_mode == "dynamic_gating"
                    else None),
                "attn_num_heads": attn_num_heads,
                "attn_key_dim": attn_key_dim,
                "attn_dropout": attn_dropout,
                "window_size": window_size,
                "sensors_to_use": list(sensors_to_use),
                "dropout_rate": dropout_rate,
                "batch_size": batch_size,
                "learning_rate_initial": float(settings.get("learning_rate", 1e-3)),
                "validation_fraction": validation_fraction,
                "experiment_seed": experiment_seed,
                "reduce_lr_patience": reduce_lr_patience,
                "early_stopping_patience": early_stopping_patience,
                "training_engine_ids": [int(v) for v in train_engine_ids],
                "validation_engine_ids": [int(v) for v in val_engine_ids],
            }

            meta = load_meta(meta_path)
            initial_epoch = 0
            best_val_loss = None
            best_epoch = 0

            checkpoint_files_exist = any(
                os.path.exists(path)
                for path in (best_path, latest_path, meta_path)
            )

            if resume_from_checkpoint:
                if not os.path.exists(latest_path) or meta is None:
                    raise FileNotFoundError(
                        "Cannot resume: both the latest checkpoint and its metadata "
                        "must exist. Expected:\n"
                        f"{latest_path}\n{meta_path}"
                    )

                saved_config = meta.get("experiment_config")
                if saved_config != experiment_config:
                    raise ValueError(
                        "The saved checkpoint was created with different experiment "
                        "settings or a different engine split. Do not resume it under "
                        "the current configuration. Use the matching settings or start "
                        "a new experiment with a new model name."
                    )

                print("\nResuming from latest completed epoch:", latest_path)
                model = tf.keras.models.load_model(
                    latest_path,
                    custom_objects={
                        "MCDropout": MCDropout,
                        "SensorGating": SensorGating,
                        "TemporalGating": TemporalGating,
                        "DynamicSensorTimeGating": DynamicSensorTimeGating,
                    },
                    compile=True,
                )
                if model.optimizer is None:
                    raise RuntimeError(
                        "The latest checkpoint does not contain a compiled optimizer; "
                        "full-state resuming is unavailable."
                    )

                initial_epoch = int(meta["last_epoch"])
                best_val_loss = meta.get("best_val_loss")
                best_epoch = int(meta.get("best_epoch", 0))

            else:
                if checkpoint_files_exist:
                    raise FileExistsError(
                        "Checkpoint files already exist for this experiment. To avoid "
                        "overwriting previous results, set resume_from_checkpoint=true "
                        "to continue, or change the experiment settings/model name for "
                        "a fresh run."
                    )

                model = build_model(attention_mode)
                optimizer = tf.keras.optimizers.Adam(
                    learning_rate=float(settings.get("learning_rate", 1e-3))
                )
                model.compile(
                    optimizer=optimizer,
                    loss="mse",
                    metrics=["mae"],
                )


            model.summary()

            if initial_epoch >= epochs:
                print(f"Training already reached {initial_epoch}/{epochs} epochs.")
                print("No further training is required.")
                continue

            best_checkpoint = ModelCheckpoint(
                filepath=best_path,
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                save_weights_only=False,
                verbose=1,
            )
            if best_val_loss is not None:
                best_checkpoint.best = float(best_val_loss)

            reduce_lr = ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=reduce_lr_patience,
                min_lr=1e-7,
                verbose=1,
                min_delta=1e-4,
                mode="min",
            )
            early_stopping = EarlyStopping(
                monitor="val_loss",
                patience=early_stopping_patience,
                mode="min",
                restore_best_weights=True,
                verbose=1,
            )

            if best_val_loss is not None:
                reduce_lr.best = float(best_val_loss)
                early_stopping.best = float(best_val_loss)

            callback_state = meta.get("callback_state", {}) if meta else {}
            if resume_from_checkpoint:
                reduce_lr.wait = int(callback_state.get("reduce_lr_wait", 0))
                reduce_lr.cooldown_counter = int(
                    callback_state.get("reduce_lr_cooldown_counter", 0)
                )
                early_stopping.wait = int(
                    callback_state.get("early_stopping_wait", 0)
                )
                if "reduce_lr_best" in callback_state:
                    reduce_lr.best = float(callback_state["reduce_lr_best"])
                if "early_stopping_best" in callback_state:
                    early_stopping.best = float(
                        callback_state["early_stopping_best"]
                    )

            latest_callback = LatestCheckpointAndMeta(
                latest_path=latest_path,
                meta_path=meta_path,
                experiment_config=experiment_config,
                reduce_lr_callback=reduce_lr,
                early_stopping_callback=early_stopping,
                initial_best_val_loss=best_val_loss,
                initial_best_epoch=best_epoch,
            )

            print(f"Starting fit at epoch {initial_epoch + 1} of {epochs}...")

            try:
                history = model.fit(
                    x_train,
                    y_train,
                    batch_size=batch_size,
                    initial_epoch=initial_epoch,
                    epochs=epochs,
                    validation_data=(x_val, y_val),
                    callbacks=[
                        best_checkpoint,
                        reduce_lr,
                        early_stopping,
                        latest_callback,
                    ],
                    shuffle=True,
                    verbose=1,
                )
            except KeyboardInterrupt:
                print(
                    "\nTraining interrupted. The latest completed epoch is saved "
                    "in the *_latest.keras checkpoint and metadata file."
                )
                raise

            plot_statistics(history, initial_epoch=initial_epoch)

            final_meta = load_meta(meta_path) or {}
            print("\nTraining finished.")
            print("Last completed epoch:", final_meta.get("last_epoch"))
            print("Best epoch:", final_meta.get("best_epoch"))
            print("Best validation loss:", final_meta.get("best_val_loss"))
            print("Best model:", best_path)
            print("Latest resumable model:", latest_path)

        # --------------------------------------------------
        # TESTING: use the best-validation checkpoint
        # --------------------------------------------------
        elif test_model:
            prepared_data = input_format_prep(
                data_subset,
                window_size,
                skipped_sensors,
                return_engine_ids=False,
            )
            samples = np.asarray(prepared_data[0], dtype=np.float32)
            target_ruls = np.asarray(prepared_data[1], dtype=np.float32)
            samples = np.expand_dims(samples, axis=-1)

            expected_shape = (len(sensors_to_use), window_size, 1)
            if samples.shape[1:] != expected_shape:
                raise ValueError(
                    f"Unexpected test input shape {samples.shape}; "
                    f"expected (samples, {expected_shape})."
                )

            if not os.path.exists(best_path):
                raise FileNotFoundError(
                    f"Best trained model not found: {best_path}"
                )

            print("\nLoading best-validation model:", best_path)
            model = tf.keras.models.load_model(
                best_path,
                custom_objects={
                        "MCDropout": MCDropout,
                        "SensorGating": SensorGating,
                        "TemporalGating": TemporalGating,
                        "DynamicSensorTimeGating": DynamicSensorTimeGating,
                    },
                compile=False,
            )

            test_montecarlo_output(
                model,
                samples,
                target_ruls,
                test_runs,
                flight_cycles,
                data_subset,
                output_tag=model_name.replace(f"{data_subset}_", "", 1),
            )

            print("Testing finished for", data_subset)


if __name__ == "__main__":
    main()
