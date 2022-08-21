from calendar import c
import os
import numpy as np
from glob import glob
from PIL import Image
import torch.utils.data as data
import torchvision.transforms as transforms
from sklearn.neighbors import NearestNeighbors

def open_image(path):
    return Image.open(path).convert("RGB")

dataset_folder="/Volumes/develop/Github/small"
val_set_folder = os.path.join(dataset_folder, "eval")
test_set_folder = os.path.join(dataset_folder, "test")
# train_set_folder = os.path.join(dataset_folder, "train")
database_folder = os.path.join(test_set_folder, "database")
queries_folder = os.path.join(test_set_folder, "queries_v1")
dataset_name = os.path.basename(dataset_folder)


database_paths = sorted(glob(os.path.join(database_folder, "**", "*.jpg"), recursive=True))
queries_paths  = sorted(glob(os.path.join(queries_folder, "**", "*.jpg"),  recursive=True))

print(database_paths[0])
print(queries_paths[0])

database_utms = np.array([(path.split("@")[1], path.split("@")[2]) for path in database_paths]).astype(np.float64)
queries_utms  = np.array([(path.split("@")[1], path.split("@")[2]) for path in queries_paths]).astype(np.float64)

print(database_utms[0])
print(queries_utms[0])

base_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

knn = NearestNeighbors(n_jobs=-1)
knn.fit(database_utms)
positives_per_query = knn.radius_neighbors(queries_utms,radius=25,return_distance=False)

images_paths  = [p for p in database_paths]
images_paths += [p for p in queries_paths]

database_num = len(database_paths)
queries_num  = len(queries_paths)

print(database_num,queries_num)

index=100

image_path = images_paths[index]
pil_img = open_image(image_path)
pil_img.show()

blur1 = transforms.GaussianBlur(kernel_size=(13,13), sigma=1)
blur2 = transforms.GaussianBlur(kernel_size=(13,13), sigma=3)
blur3 = transforms.GaussianBlur(kernel_size=(13,13), sigma=20)
aug1 = blur1(pil_img)
aug2 = blur2(pil_img)
aug3 = blur3(pil_img) 
aug1.show()
aug2.show()
aug3.show()




# def __getitem__(index):
#     image_path = images_paths[index]
#     pil_img = open_image(image_path)
#     normalized_img = base_transform(pil_img)
#     return normalized_img, index
    
    
# def get_positives():
#     return positives_per_query
