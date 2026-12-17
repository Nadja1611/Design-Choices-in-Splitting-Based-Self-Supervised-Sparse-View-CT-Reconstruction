import torch
import torch.nn as nn
import torch.nn.functional as F

# The original version of this code can be found here:
# https://github.com/milesial/Pytorch-UNet
# The original was modified, resulting in:
# https://github.com/ahendriksen/noise2inverse/blob/master/noise2inverse/unet.py
# We further modified that version:
# - To support different network depths
# - We replaced batch normalization with group normalization


class DoubleConv(nn.Module):
    """(conv => GN => ReLU) * 2"""

    def __init__(self, in_ch, out_ch, group_ch):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(group_ch, out_ch, affine=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(group_ch, out_ch, affine=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class InConv(nn.Module):
    def __init__(self, in_ch, out_ch, group_ch):
        super(InConv, self).__init__()
        self.conv = DoubleConv(in_ch, out_ch, group_ch)

    def forward(self, x):
        x = self.conv(x)
        return x


class Down(nn.Module):
    def __init__(self, in_ch, out_ch, group_ch):
        super(Down, self).__init__()
        self.mpconv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch, group_ch))

    def forward(self, x):
        x = self.mpconv(x)
        return x


class Up(nn.Module):
    def __init__(self, in_ch, out_ch, group_ch, bilinear=False):
        super(Up, self).__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        self.conv = DoubleConv(in_ch, out_ch, group_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffX = x1.size()[2] - x2.size()[2]
        diffY = x1.size()[3] - x2.size()[3]
        x2 = F.pad(x2, (diffX // 2, int(diffX / 2), diffY // 2, int(diffY / 2)))
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x


class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        x = self.conv(x)
        return x


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, n_features=64, n_depth=4, n_group_channels=8):
        super(UNet, self).__init__()
        self.n_depth = n_depth
        
        self.inc = InConv(n_channels, n_features, n_group_channels)
        self.downs = []
        self.ups = []
        
        for i in range(n_depth):
            n_in_features = n_features * (2 ** i)
            if i == n_depth-1:
                n_out_features = n_in_features
            else:
                n_out_features = n_in_features * 2
                
            self.downs.append(Down(n_in_features, n_out_features, n_group_channels))
            self.add_module(f"down_{i}", self.downs[-1])

        for i in range(n_depth):
            n_in_features = n_features * (2 ** (n_depth-i))
            if i == n_depth-1:
                n_out_features = n_in_features // 2
            else:
                n_out_features = n_in_features // 4
            
            self.ups.append(Up(n_in_features, n_out_features, n_group_channels))#, bilinear=True))
            self.add_module(f"up_{i}", self.ups[-1])
            
        self.outc = OutConv(n_features, n_classes)

    def forward(self, x):
        H, W = x.shape[2:]
        
        Hp, Wp = ((-H % (2 ** self.n_depth)), (-W % (2 ** self.n_depth)))
        padding = (Wp // 2, Wp - Wp // 2, Hp // 2, Hp - Hp // 2)
        reflect = nn.ReflectionPad2d(padding)
        x = reflect(x)
        
        x_n = [self.inc(x)]
        for down in self.downs:
            x_n.append(down(x_n[-1]))

        x = self.ups[0](x_n[-1], x_n[-2])
        for i in range(1, self.n_depth):
            x = self.ups[i](x, x_n[-(i+2)])

        x = self.outc(x)

        H2 = H + padding[2] + padding[3]
        W2 = W + padding[0] + padding[1]
        return x[:, :, padding[2] : H2 - padding[3], padding[0] : W2 - padding[1]]

    def clear_buffers(self):
        pass
