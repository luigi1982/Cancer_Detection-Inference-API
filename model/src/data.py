import h5py
from torch.utils.data import Dataset


class PCamDataset(Dataset):

    def __init__(self, path_images, path_labels, transform=None, filter=[32889, 121632, 250861, 260375]):
        self.path_images = path_images
        self.path_labels = path_labels
        self.bad_indices = filter
        self.transform = transform

        with h5py.File(self.path_images, 'r') as f:
            n = f['x'].shape[0]

        self.valid_indices = [i for i in range(n) if i not in self.bad_indices]

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):

        idx = self.valid_indices[idx]

        # get the image
        with h5py.File(self.path_images, 'r') as f:
            image = f['x'][idx]

        # get the label
        with h5py.File(self.path_labels, 'r') as f:
            label = f['y'][idx]

        if self.transform:
            image = self.transform(image)

        return image, label