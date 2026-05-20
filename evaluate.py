import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import seaborn as sns
from config import *

model = load_model(MODEL_PATH)

test_path = r"D:\cnn\face_detection_DP_Project\face_mask_images_dataset\New Masks Dataset\Test"

datagen = ImageDataGenerator(rescale=1./255)

test_gen = datagen.flow_from_directory(
    test_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

preds = model.predict(test_gen)
y_pred = np.argmax(preds, axis=1)

# Classification report
print(classification_report(test_gen.classes, y_pred))

# Confusion matrix
cm = confusion_matrix(test_gen.classes, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", xticklabels=test_gen.class_indices, yticklabels=test_gen.class_indices)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()