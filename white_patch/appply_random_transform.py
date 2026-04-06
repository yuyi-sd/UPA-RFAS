import random
from torchvision import transforms
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import math
from torchvision.utils import save_image

class RandomPatchTransform:
    def __init__(self, device, resize_patch):
        self.device = device
        self.angle = 30
        self.shx = 0.2
        self.shy = 0.2
        self.resize_patch = resize_patch

    def normalize(self, images, mean, std):
        images = images - mean[None, :, None, None]
        images = images / std[None, :, None, None]
        return images

    def denormalize(self,images, mean, std):
        images = images * std[None, :, None, None]
        images = images + mean[None, :, None, None]
        return images

    def rotation_matrix(self,theta):
        theta = np.deg2rad(theta)
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        return np.array([
            [cos_theta, -sin_theta, 0],
            [sin_theta, cos_theta, 0],
            [0, 0, 1]
        ], dtype=np.float32)

    def shear_matrix(self,shx, shy):
        return np.array([
            [1, shx, 0],
            [shy, 1, 0],
            [0, 0, 1]
        ], dtype=np.float32)
        
    def simulation_random_patch(self, image, patch, geometry=False,colorjitter=False,angle=1,shx=0.1,shy=0.1,position=(0,0)):
        
        # random paste patch to images
        # param:
        # image (numpy.ndarray):  ndarray image [224,224,3]
        # patch (torch.Tensor):  [3, patch_height, patch_width] patch

        # return:
        # torch.Tensor: batch img with patch added
        image = torch.from_numpy(image)
        image = image.permute(2,0,1)
        img_channels, img_height, img_width = image.shape
        if patch is not None:

            canvas = torch.ones(img_channels, img_height, img_width).to(self.device) * -100
            patch_channels, patch_height, patch_width = patch.shape
            patch = torch.from_numpy(np.asarray(torchvision.transforms.ToPILImage()(patch))).permute(2, 0, 1)

            # x = 160
            # y = 80

            x,y = position[0],position[1]
            canvas[:, y:y + patch_height, x:x + patch_width] = patch

            if geometry:
                R = self.rotation_matrix(angle)
                # T = translation_matrix(tx, ty)
                S = self.shear_matrix(shx, shy)
                # combined_matrix = np.dot(T, np.dot(S, R))
                combined_matrix = np.dot(S, R)
                affline_matrix = torch.tensor(combined_matrix)
                canvas = self.apply_affine_transform(canvas, affline_matrix)

            image = torch.where(canvas < 0, image, canvas)
            
        return image.squeeze(0).permute(1,2,0).numpy().astype(np.uint8)
    
    def combined_transform_matrix(self):
        if np.random.rand() < 0.2:
            return torch.tensor(np.eye(3, dtype=np.float32))
        else:
            angle = np.random.uniform(-self.angle, self.angle)
            shx = np.random.uniform(-self.shx, self.shx)
            shy = np.random.uniform(-self.shy, self.shy)

            R = self.rotation_matrix(angle)
            S = self.shear_matrix(shx, shy)
            combined_matrix = np.dot(S, R)
            return torch.tensor(combined_matrix)

    def apply_affine_transform(self,image, transform_matrix):
        if image.ndim == 4:
            image = image.squeeze(0)
        affine_matrix = transform_matrix[:2, :].unsqueeze(0)  # [1, 2, 3]

        grid = F.affine_grid(affine_matrix, image.unsqueeze(0).size(), align_corners=False)

        transformed_image = F.grid_sample(image.unsqueeze(0), grid, align_corners=False,padding_mode='border')

        return transformed_image

    def apply_random_patch_batch(self, images, patch, mean, std,geometry,dataset="", return_state=False, return_unnorm=False):
        modified_images = []
        patch_mask = []
        states = []
        # apply patch to each image in the batch
        unnorm_list=[]
        for im in images:
            if not isinstance(im, torch.Tensor):
                im = torchvision.transforms.ToTensor()(im).to(self.device)
            img_channels, img_height, img_width = im.shape
            if patch is not None:
                
                canvas = torch.ones(img_channels, img_height, img_width).to(self.device) * -100
                mask = torch.zeros(1, img_height, img_width, device=self.device)

                if self.resize_patch:
                    scale = random.uniform(0.61, 1.39) #~ 1%~5%
                    height, width = int(patch_height * scale), int(patch_width * scale)  # random scale patch
                    patch = transforms.Resize((height, width))(patch)

                patch_channels, patch_height, patch_width = patch.shape

                max_x = img_width - patch_width
                max_y = img_height - patch_height

                # x = random.randint(0, max_x)
                # y = random.randint(0, max_y)
                x=0
                y=0
                canvas[:, y:y + patch_height, x:x + patch_width] = patch
                mask[:, y:y + patch_height, x:x + patch_width] = 1.0

                if geometry:
                    affline_matrix = self.combined_transform_matrix().to(self.device)
                    canvas = self.apply_affine_transform(canvas, affline_matrix)
                    mask = self.apply_affine_transform(mask, affline_matrix)
                    mask = mask.squeeze(0)

                im = torch.where(canvas < -20, im, canvas)
                unnorm_list.append(im.unsqueeze(0))
                # 确保在 [0,1] 区间
                save_im = torch.clamp(im, 0, 1)

                # 如果是 [C,H,W]，可以直接用 torchvision 的 save_image
                save_image(save_im[0], f"./patch+img_{dataset}.png")
            im0 = self.normalize(im, mean[0].to(self.device), std[0].to(self.device))
            im1 = self.normalize(im, mean[1].to(self.device), std[1].to(self.device))

            modified_images.append(torch.cat([im0,im1],dim=1))
            patch_mask.append(mask.unsqueeze(0))
            if return_state:
                states.append({"y": int(y), "x": int(x), "theta": affline_matrix})
        patch_mask = torch.cat(patch_mask, dim=0)
        if return_state:
            return torch.cat(modified_images, dim=0), (patch_mask > 0.5).float(), states
        if return_unnorm:
            return torch.cat(modified_images, dim=0), (patch_mask > 0.5).float(), torch.cat(unnorm_list,dim=0)
        else:
            return torch.cat(modified_images, dim=0), (patch_mask > 0.5).float()
        
    def apply_with_state(self, images, patch, states, mean, std, dataset=""):
        modified_images, patch_masks = [], []
        C0, H0, W0 = patch.shape

        for im, st in zip(images, states):
            if not isinstance(im, torch.Tensor):
                im = torchvision.transforms.ToTensor()(im).to(self.device)
            C, H, W = im.shape

            y, x, theta = st["y"], st["x"], st["theta"]

            canvas = torch.ones(C, H, W, device=self.device) * -100
            mask   = torch.zeros(1, H, W, device=self.device)
            canvas[:, y:y+H0, x:x+W0] = patch
            mask[:,   y:y+H0, x:x+W0] = 1.0

            if theta is not None:
                canvas = self.apply_affine_transform(canvas, theta)
                mask   = self.apply_affine_transform(mask,   theta)

            im_patched = torch.where(canvas < -20, im, canvas)

            im0 = self.normalize(im_patched, mean[0].to(self.device), std[0].to(self.device))
            im1 = self.normalize(im_patched, mean[1].to(self.device), std[1].to(self.device))
            modified_images.append(torch.cat([im0, im1], dim=1))
            patch_masks.append(mask.unsqueeze(0))

        modified_images = torch.cat(modified_images, dim=0)
        patch_mask = torch.cat(patch_masks, dim=0).gt(0.5).float()
        return modified_images, patch_mask

    def clean_process(self, images, mean, std):
        modified_images = []
        # apply patch to each image in the batch
        for im in images:
            im = torchvision.transforms.ToTensor()(im).to(self.device)
            img_channels, img_height, img_width = im.shape
            
            im0 = self.normalize(im, mean[0].to(self.device), std[0].to(self.device))
            im1 = self.normalize(im, mean[1].to(self.device), std[1].to(self.device))

            modified_images.append(torch.cat([im0,im1],dim=1))
        return torch.cat(modified_images, dim=0)
    
    def apply_block_or_band(self, images, block_size, mode="band", stride=1):
        """
        Apply deterministic block/band masking for derandomized smoothing.

        Args:
            images: batch of images (B, C, H, W) or list of PIL images
            block_size: int, size of block (s) or band width
            mode: "block" or "band"
            mean, std: normalization params, list of 2 (for dual stream case)

        Returns:
            all_modified_images: list of length N, each element is a tensor (B, 2*C, H, W)
                                where N = H*W (block) or W (band)
        """
        if isinstance(images, list):
            images = torch.stack([torchvision.transforms.ToTensor()(im) for im in images]).to(self.device)

        B, C, H, W = images.shape
        K = 14
        stride = int(math.ceil((H - block_size + 1)/K))
        m = block_size + stride - 1
        all_modified_images = []
         

        if mode == "block":
            masked_images = torch.zeros_like(images).to(self.device)
            for y in range(0,H - m + 1, stride):
                for x in range(0,W - m + 1, stride):
                    mod_images = images.clone()
                    mod_images[:, :, y:y+m, x:x+m] = masked_images[:, :, y:y+m, x:x+m]
                    all_modified_images.append(mod_images)
            if (H - m)%stride!=0:
                mod_images = images.clone()
                mod_images[:, :, H - m:H, W-m:W] = masked_images[:, :, H - m:H, W-m:W]
                all_modified_images.append(mod_images)


        elif mode == "band":
            # traverse all vertical bands of width s
            for x in range(W - block_size + 1):
                masked_images = torch.zeros_like(images).to(self.device)
                masked_images[:, :, :, x:x+block_size] = images[:, :, :, x:x+block_size]
                all_modified_images.append(masked_images)
        elif mode == "rband":
            for x in range(W - block_size + 1):
                masked_images = torch.zeros_like(images).to(self.device)
                masked_images[:, :, x:x+block_size, :] = images[:, :, x:x+block_size, :]
                all_modified_images.append(masked_images)
        elif mode == "sample":
            masked_images = torch.zeros_like(images).to(self.device)
            for b in range(0,H - m + 1,stride):
                mod_images = images.clone()
                mod_images[:, :, :, b:b+m] = masked_images[:, :, :, b:b+m]
                all_modified_images.append(mod_images)
        elif mode == "vsample":
            N_blocks = math.ceil(W*B / block_size)
            images = images.permute(1, 2, 0, 3).reshape(C, H, B*W)
            for k in range(K):
                masked_images = torch.zeros_like(images).to(self.device)
                for b in range(N_blocks):
                    if b % K == k:
                        x_start = b * block_size
                        x_end = min((b + 1) * block_size, H)
                        masked_images[:, :, x_start:x_end] = images[:, :, x_start:x_end]
                masked_images = masked_images.reshape(C, H, B, W).permute(2, 0, 1, 3)
                all_modified_images.append(masked_images)
        elif mode == "vrsample":
            N_blocks = math.ceil(H*B / block_size)
            images = images.permute(1, 0, 2, 3).reshape(C, B*H, W)
            for k in range(K):
                masked_images = torch.zeros_like(images).to(self.device)
                for b in range(N_blocks):
                    if b % K == k:
                        x_start = b * block_size
                        x_end = min((b + 1) * block_size, H)
                        masked_images[:, x_start:x_end,:] = images[:, x_start:x_end, :]
                masked_images = masked_images.reshape(C, B, H, W).permute(1, 0, 2, 3)
                all_modified_images.append(masked_images)
        elif mode == "rsample":
            N_blocks = math.ceil(H / block_size)
            for k in range(K):
                masked_images = torch.zeros_like(images).to(self.device)
                for b in range(N_blocks):
                    if b % K == k:
                        y_start = b * block_size
                        y_end = min((b + 1) * block_size, H)
                        masked_images[:, :, y_start:y_end, :] = images[:, :, y_start:y_end, :]
                all_modified_images.append(masked_images)


        else:
            raise ValueError(f"Unknown mode {mode}, choose 'block' or 'band'")

        return all_modified_images  # list of length N


    def random_paste_patch(self, images, patch, mean, std):
        modified_images = []
        for im in images:
            im = torchvision.transforms.ToTensor()(im).to(self.device)
            img_channels, img_height, img_width = im.shape

            canvas = torch.ones(img_channels, img_height, img_width).to(self.device)*-100
            patch_channels, patch_height, patch_width = patch.shape

            max_x = img_width - patch_width
            max_y = img_height - patch_height
            x = random.randint(0, max_x)
            y = random.randint(0, max_y)
            canvas[:, y:y + patch_height, x:x + patch_width] = patch

            im = torch.where(canvas != -100, canvas, im)
            im0 = self.normalize(im, mean[0].to(self.device), std[0].to(self.device))
            im1 = self.normalize(im, mean[1].to(self.device), std[1].to(self.device))

            modified_images.append(torch.cat([im0,im1],dim=1))
        return torch.cat(modified_images, dim=0)

    def paste_patch_fix(self, images, patch, mean, std, inference=False):

        canvas_list = []
        modified_images = []
        for im in images:
            im = torchvision.transforms.ToTensor()(im).to(self.device)
            img_channels, img_height, img_width = im.shape

            canvas = torch.ones(img_channels, img_height, img_width).to(self.device)*-100
            patch_channels, patch_height, patch_width = patch.shape

            max_x = img_width - patch_width
            max_y = img_height - patch_height

            x = random.randint(0, max_x)
            y = random.randint(0, max_y)

            canvas[:, y:y + patch_height, x:x + patch_width] = patch

            im = torch.where(canvas != -100, canvas, im)
            im0 = self.normalize(im, mean[0].to(self.device), std[0].to(self.device))
            im1 = self.normalize(im, mean[1].to(self.device), std[1].to(self.device))

            modified_images.append(torch.cat([im0,im1],dim=1))
            canvas_list.append(canvas)
        if inference:
            return torch.cat(modified_images, dim=0), canvas_list
        else:
            return torch.cat(modified_images, dim=0)

    def im_process(self, images, mean, std):
        modified_images = []
        for im in images:
            im = torchvision.transforms.ToTensor()(im).to(self.device)
            im0 = self.normalize(im, mean[0].to(self.device), std[0].to(self.device))
            im1 = self.normalize(im, mean[1].to(self.device), std[1].to(self.device))
            modified_images.append(torch.cat([im0,im1],dim=1))
        return torch.cat(modified_images, dim=0)
