import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, mean_absolute_error
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image_dataset_from_directory

# -----------------------------
# 1. Dataset Setup (UTKFace)
# -----------------------------
# UTKFace file format: age_gender_race_date.jpg
# Example: 25_0_1_20170109150557335.jpg  -> age=25, gender=0 (male)

def parse_filename(filename):
    try:
        age, gender, *_ = filename.split("_")
        return int(age), int(gender)
    except:
        return None, None

img_dir = "path_to_utkface_folder"
files = [f for f in os.listdir(img_dir) if f.endswith(".jpg")]

ages, genders, paths = [], [], []
for f in files:
    age, gender = parse_filename(f)
    if age is not None:
        ages.append(age)
        genders.append(gender)
        paths.append(os.path.join(img_dir, f))

ages = np.array(ages)
genders = np.array(genders)

# -----------------------------
# 2. Preprocessing
# -----------------------------
IMG_SIZE = (128, 128)

datagen = ImageDataGenerator(
    validation_split=0.2,
    rescale=1./255,
    horizontal_flip=True
)

train_gen = datagen.flow_from_dataframe(
    dataframe={"filename": paths, "age": ages, "gender": genders},
    directory=None,
    x_col="filename",
    y_col=["gender", "age"],
    target_size=IMG_SIZE,
    batch_size=32,
    class_mode="multi_output",
    subset="training"
)

val_gen = datagen.flow_from_dataframe(
    dataframe={"filename": paths, "age": ages, "gender": genders},
    directory=None,
    x_col="filename",
    y_col=["gender", "age"],
    target_size=IMG_SIZE,
    batch_size=32,
    class_mode="multi_output",
    subset="validation"
)

# -----------------------------
# 3. Multi-output Model
# -----------------------------
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(128,128,3))
base_model.trainable = False  # freeze base

x = layers.GlobalAveragePooling2D()(base_model.output)

# Gender head (binary classification)
gender_out = layers.Dense(2, activation="softmax", name="gender_output")(x)

# Age head (regression)
age_out = layers.Dense(1, activation="linear", name="age_output")(x)

model = models.Model(inputs=base_model.input, outputs=[gender_out, age_out])

# -----------------------------
# 4. Compile Model
# -----------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss={
        "gender_output": "sparse_categorical_crossentropy",
        "age_output": "mse"
    },
    metrics={
        "gender_output": "accuracy",
        "age_output": "mae"
    }
)

model.summary()

# -----------------------------
# 5. Train Model
# -----------------------------
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5
)

# -----------------------------
# 6. Evaluate Model
# -----------------------------
val_preds = model.predict(val_gen)
gender_preds = np.argmax(val_preds[0], axis=1)
age_preds = val_preds[1].flatten()

true_genders = val_gen.labels[0]
true_ages = val_gen.labels[1]

print("Gender Accuracy:", accuracy_score(true_genders, gender_preds))
print("Age MAE:", mean_absolute_error(true_ages, age_preds))
