import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from ultralytics import YOLO

# Load YOLO model
model = YOLO(r'C:\Graduation Project\Module\yolo11n.pt')

# Define data path and parameters
data_path = r'C:\Graduation Project\Training_Dataset\data.yaml'
epochs = 50
batch = 8
imgsz = 640
save_dir = r'C:\Graduation Project\output'

# Train the model and specify the output directory
model.train(data=data_path, epochs=epochs, batch=batch, imgsz=imgsz, project=save_dir, name='custom_yolo_training')
