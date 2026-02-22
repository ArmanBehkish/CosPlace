from fileinput import filename
import cv2 as cv
from PIL import Image
import os
import torchvision.transforms as T
import torch

class CustomGaussianBlur(T.GaussianBlur):
    # for doing guassian blur on single/batch image/of images - added by AB
    def __init__(self, kernel_size=(13,13), sigma=1):
        super().__init__(kernel_size=kernel_size, sigma=sigma)
    def forward(self, images):
        gaussianblur = super(CustomGaussianBlur, self).forward
        if len(images.shape) == 4: 
            B, C, H, W = images.shape
            blur1_images = [gaussianblur(img).unsqueeze(0) for img in images]
            #print("the shape of one image after blur in batch mode: ",blur1_images[0].shape)
            blur1_images = torch.cat(blur1_images)
            return blur1_images
        elif len(images.shape) == 3:
            C, H, W = images.shape
            blur1_image = gaussianblur(images)
            return blur1_image
        else:
            raise AssertionError(f"images should be a batch of images,or a single image, but it has shape {images.shape}")


image_path = "/Volumes/BOOTCAMP/Polito Data Science Master All/---Second Term/Machine learning and Deep learning/Project/datasets/tokyo_xs/test/database"
image_name = "@0382923.53@3947225.78@54@S@035.66195@0139.70652@qSGsGKDdsoCXat7I_B9Whw@08@@@@@@@.jpg"


# A = cv.imread(os.path.join(image_path,image_name))
# # print(A.shape)
# # T.functional.to_pil_image(A).show()

# # generate Gaussian pyramid for A
# G = A.copy()
# gpA = [G]
# for i in range(4):
#     G = cv.pyrDown(G)
#     gpA.append(G)
# # [T.functional.to_pil_image(i).show() for i in gpA]
# # print(len(gpA))

# # generate Laplacian Pyramid for A
# # lpA = [gpA[5]]
# # for i in range(5,0,-1):
# #     GE = cv.pyrUp(gpA[i])
# #     L = cv.subtract(gpA[i-1],GE)
# #     lpA.append(L)
# # [T.functional.to_pil_image(i).show() for i in lpA]


# # pil_image = Image.open(os.path.join(image_path,image_name)).convert("RGB")
# # pil_image.show()
# # tensor_image = T.functional.to_tensor(pil_image)
# transform = T.Compose([T.ColorJitter(brightness=0.7,
#                                     contrast=0.7,
#                                     saturation=0.7,
#                                     hue=0.5),
#                     T.RandomResizedCrop([512, 512], scale=[0.5, 1]),
#                     T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#                 ])
# gpA = [T.functional.to_tensor(i) for i in gpA]
# images = [transform(gpA[i]) for i in range(4)]
# [T.functional.to_pil_image(i).show() for i in images]
# # print(tensor_image.shape)

# # T.functional.to_pil_image(tensor_image).show()

filename = os.path.join(image_path,image_name)
pil_img1 = Image.open(filename).convert("RGB")
pil_img1.show()
tensor_image = T.functional.to_tensor(pil_img1)
images_batch = tensor_image

blurs = [CustomGaussianBlur(kernel_size=(13,13), sigma=x) for x in (1,3,20)]
scaled_images = [blurs[i](images_batch) for i in range(3)]
[T.functional.to_pil_image(scaled_images[i].squeeze(0)).show() for i in range(3)]

# # passing one image
# blur1_image = blurs[0](tensor_image)
# T.functional.to_pil_image(blur1_image.squeeze(0)).show()
# #passing batch of images
# blur1_images = blurs[0](images_batch)
# T.functional.to_pil_image(blur1_images[0]).show()