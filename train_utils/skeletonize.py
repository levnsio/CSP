import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Skel_type(nn.Module):
    """Select a skeletonizer; extra options configure the CSP layer only."""

    def __init__(self, num_iter, device, num_classes, half_kersize=1,
                 skel_type='m', **simplepoint_options):
        super().__init__()
        self.type = skel_type
        if skel_type == 's':
            self.model = SimplepointLayer(
                half_kersize, device, num_classes, num_iter,
                **simplepoint_options)
        elif skel_type == 'm':
            if simplepoint_options:
                raise TypeError('CSP options require skel_type="s".')
            self.model = MorphLayer(device, num_classes, half_kersize,
                                    num_iter=num_iter)
        elif skel_type == 'b':
            if simplepoint_options:
                raise TypeError('CSP options require skel_type="s".')
            self.model = skel_be(probabilistic=True,
                                 simple_point_detection='EulerCharacteristic',
                                 num_iter=num_iter)
        else:
            raise ValueError('skel_type must be "m", "s", or "b".')

    def forward(self, img):
        return self.model.skel(img) if self.type == 'm' else self.model(img)


class SimplepointLayer(nn.Module):
    """CSP equations (3)-(4), using the paper's alpha=16, tau=.5, sigma=.2.

    Input is BCHW probabilities. For C > 1, channel zero is the background
    of mutually exclusive softmax classes, as in the original implementation.
    Independent multilabel channels must be passed separately.

    ``alpha`` directly multiplies the difference minus tau; it is never squared.
    Paper defaults are identical for all channel counts. Coordinates (x1,x2)
    mean (row,column), so the four subfields are 00,10,01,11. Endpoints are
    checked once per outer iteration, as in Algorithm 1.
    Half/bfloat16 inputs use float32 arithmetic/output for loss stability.
    Implementation convention: X={u>threshold}, m is the complete membership
    indicator of N4^2(x, X^c), including each neighbor's own background label.
    The PDF does not specify how X is obtained from a continuous image.
    Optional topology_guard is an additional threshold safety mechanism;
    it is OFF by default because it is not part of the paper's equation (3).
    The smooth paper formula alone does not enforce exact binary invariance.
    No straight-through estimator or custom backward is used.
    """

    _ring_positions = ((0, 0), (0, 1), (0, 2), (1, 2),
                       (2, 2), (2, 1), (2, 0), (1, 0))
    _subfields = ((0, 0), (1, 0), (0, 1), (1, 1))

    def __init__(self, half_size, device, num_classes, num_iter=5, *,
                 alpha=16.0, tau=0.5, sigma=0.2, threshold=0.5,
                 recheck_endpoints=False, topology_guard=True):
        super().__init__()
        if half_size != 1:
            raise ValueError('CSP simple points require a 3x3 neighborhood (half_size=1).')
        if not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError('num_classes must be a positive integer.')
        self._check_iterations(num_iter)
        self.device = device  # Kept for compatibility; allocations follow input.
        self.num_class = num_classes
        self.num_iter = num_iter
        self.alpha = float(16.0 if alpha is None else alpha)
        self.tau = float(tau)
        self.sigma = float(0.2 if sigma is None else sigma)
        self.threshold = float(threshold)
        self.recheck_endpoints = bool(recheck_endpoints)
        self.topology_guard = bool(topology_guard)
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError('alpha must be finite and positive.')
        if not math.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError('sigma must be finite and positive.')
        if not 0 <= self.tau <= 1:
            raise ValueError('tau must lie in [0, 1].')
        if not 0 < self.threshold < 1:
            raise ValueError('threshold must lie in (0, 1).')
        self.unfold = nn.Unfold(kernel_size=3, padding=1, stride=1)

    @staticmethod
    def _check_iterations(num_iter):
        if isinstance(num_iter, bool) or not isinstance(num_iter, int) or num_iter < 0:
            raise ValueError('num_iter must be a nonnegative integer.')

    def build_order_masks(self, img):
        """Compatibility helper; do not pin masks to constructor's device."""
        batch, _, height, width = img.shape
        rows = torch.arange(height, device=img.device).view(-1, 1)
        cols = torch.arange(width, device=img.device).view(1, -1)
        masks = [((rows % 2 == r) & (cols % 2 == c))
                 for r, c in self._subfields]
        return torch.stack(masks).to(img.dtype)[:, None, None].expand(
            4, batch, 1, height, width)

    def patchify(self, image):
        """Return B*H*W,C,3,3 patches, retaining double precision."""
        batch, channels, height, width = image.shape
        if image.dtype in (torch.float16, torch.bfloat16):
            image = image.float()
        patches = self.unfold(image)
        return patches.transpose(1, 2).reshape(batch * height * width,
                                               channels, 3, 3)

    def _geodesic_masks(self, ring, background_binary=None):
        # Background is the complement of foreground > threshold, including ties.
        if background_binary is None:
            background_binary = tuple(value >= 1.0 - self.threshold for value in ring)
        north, east, south, west = (background_binary[i] for i in (1, 3, 5, 7))
        # A geodesic member must itself be background and be reachable.
        reachable = (north | west, north, north | east, east,
                     south | east, south, south | west, west)
        return tuple(bit & path for bit, path in zip(background_binary, reachable))

    def build_n2(self, pattern):
        if pattern.shape[-2:] != (3, 3):
            raise ValueError('build_n2 expects 3x3 patches.')
        ring = tuple(pattern[..., r, c] for r, c in self._ring_positions)
        nw, n, ne, e, se, s, sw, w = self._geodesic_masks(ring)
        zero = torch.zeros_like(n)
        return torch.stack((nw, n, ne, w, zero, e, sw, s, se), dim=-1).reshape(
            pattern.shape).to(torch.uint8)

    def _simple_score(self, ring, slope, tau, sigma, background_binary=None):
        if background_binary is None:
            background_binary = tuple(value >= 1.0 - self.threshold for value in ring)
        masks = self._geodesic_masks(ring, background_binary)
        # u_m=m*(1-u). Vectorize all eight edges in a single sigmoid/reduction.
        mask = torch.stack(masks, dim=0)
        values = torch.stack(ring, dim=0) * mask
        magnitude = (torch.roll(values, shifts=-1, dims=0) - values).abs()
        crossing = torch.sigmoid((magnitude - tau) * slope).sum(dim=0)
        score = torch.exp(-((0.5 * crossing - 1.0) ** 2) / (2.0 * sigma ** 2))
        if self.topology_guard:
            exact_crossing = (mask != torch.roll(mask, shifts=-1, dims=0)).sum(dim=0)
            score = score * (exact_crossing == 2).to(score.dtype)
        return score

    def one_process_diff(self, img, alpha=None, t=None, k=None):
        """Process background-probability patches; alpha is the direct paper slope.

        ``t`` and ``k`` retain their existing names for tau and sigma.
        """
        if img.shape[-2:] != (3, 3):
            raise ValueError('one_process_diff expects 3x3 patches.')
        ring = tuple(img[..., r, c] for r, c in self._ring_positions)
        return self._simple_score(ring,
                                  self.alpha if alpha is None else alpha,
                                  self.tau if t is None else t,
                                  self.sigma if k is None else k)

    @staticmethod
    def _neighbors(padded, height, width, row=0, col=0, stride=1):
        return tuple(padded[..., row + r:height + r:stride,
                            col + c:width + c:stride]
                     for r, c in SimplepointLayer._ring_positions)

    def _nonendpoints(self, neighbors):
        count = torch.zeros_like(neighbors[0])
        for neighbor in neighbors:
            count = count + (neighbor > self.threshold).to(count.dtype)
        return (count > 1).to(count.dtype)

    def is_edgepoint(self, img):
        # Historical name: returns ONE for a NON-endpoint, as before.
        padded = F.pad(img, (1, 1, 1, 1), value=0)
        return self._nonendpoints(self._neighbors(padded, *img.shape[-2:]))

    def forward(self, img, num_iter=None):
        if img.ndim != 4 or not img.is_floating_point():
            raise ValueError('CSP expects a floating-point BCHW probability tensor.')
        if img.shape[1] != self.num_class:
            raise ValueError('Input channels must match num_classes.')
        height, width = img.shape[-2:]
        if height < 1 or width < 1:
            raise ValueError('Spatial dimensions must be nonempty.')
        iterations = self.num_iter if num_iter is None else num_iter
        self._check_iterations(iterations)
        work = img.float() if img.dtype in (torch.float16, torch.bfloat16) else img
        if iterations == 0:
            return work
        # Background reconstruction cannot affect independent foreground channels.
        u = work if self.num_class == 1 else work[:, 1:]
        for _ in range(iterations):
            outer_nonendpoints = (None if self.recheck_endpoints
                                  else self.is_edgepoint(u))
            for row, col in self._subfields:
                if row >= height or col >= width:
                    continue
                # Process only the active subfield, avoiding full-image Unfold.
                padded = F.pad(u, (1, 1, 1, 1), value=0)
                neighbors = self._neighbors(padded, height, width, row, col, 2)
                background = tuple(1.0 - neighbor for neighbor in neighbors)
                # Compare raw foreground values: 1-u can round onto 1-threshold.
                background_binary = tuple(neighbor <= self.threshold for neighbor in neighbors)
                score = self._simple_score(background, self.alpha,
                                           self.tau, self.sigma, background_binary)
                eligible = (self._nonendpoints(neighbors) if self.recheck_endpoints
                            else outer_nonendpoints[..., row::2, col::2])
                updated = u[..., row::2, col::2] * (1.0 - eligible * score)
                next_u = u.clone()
                next_u[..., row::2, col::2] = updated
                u = next_u
        if self.num_class > 1:
            u = torch.cat((1.0 - u.sum(dim=1, keepdim=True), u), dim=1)
        return u


class MorphLayer(nn.Module):
    def __init__(self, device, in_channel, half_kersize=1, num_iter=15):
        super(MorphLayer, self).__init__()

        self.c = in_channel
        self.num_iter = num_iter
        self.half_kernel = half_kersize
        self.kernel_size = 2 * half_kersize + 1
        self.padding = half_kersize
        self.trans = nn.MaxPool2d(2 * half_kersize + 1, 1, half_kersize)
        self.avgpool = nn.AvgPool2d(2 * half_kersize + 1, 1, half_kersize, count_include_pad=False, divisor_override=1)
        self.alpha = nn.Parameter(torch.FloatTensor([5.0]), requires_grad=True).to(device)
        self.beta = nn.Parameter(torch.FloatTensor([5.0]), requires_grad=True).to(device)

    def connectivity_matrix(self, img, conn_type):

        conn = F.unfold(img, kernel_size=self.kernel_size, stride=1, padding=self.padding)
        conn = conn.view(img.size(0), img.size(1), self.kernel_size * self.kernel_size, img.size(2),
                         img.size(3)).permute(0, 1, 3, 4, 2)
        if conn_type == 4:
            indices = torch.tensor([1, 3, 4, 5, 7], device=img.device)
            conn = torch.index_select(conn, dim=-1, index=indices)

        return conn

    def erode(self, unary, is_soft=False, conn_type=8):
        if is_soft:
            unfolded = self.connectivity_matrix(unary, conn_type=8)

            erode = -torch.logsumexp(-unfolded * (self.beta ** 2), dim=-1) / (self.beta ** 2)

            # # 计算 Softmax 权重
            # weights = F.softmax(-unfolded * (self.beta ** 2), dim=-1)
            #
            # # 加权求和
            # pooled = (unfolded * weights).sum(dim=-1)
            # entropy = (weights * torch.log(weights)).sum(dim=-1)
            #
            # erode = pooled + entropy / (self.beta ** 2)
        else:
            erode = -self.trans(-unary)

        return erode

    def dilate(self, unary, is_soft=False, conn_type=8):
        if is_soft:
            unfolded = self.connectivity_matrix(unary, conn_type)

            dilate = torch.logsumexp(unfolded * (self.beta ** 2), dim=-1) / (self.beta ** 2)

            # # 计算 Softmax 权重
            # weights = F.softmax(unfolded * (self.alpha ** 2), dim=-1)
            #
            # # 加权求和
            # pooled = (unfolded * weights).sum(dim=-1)
            # entropy = (weights * torch.log(weights)).sum(dim=-1)
            #
            # dilate = pooled - entropy / (self.alpha ** 2)
        else:
            dilate = self.trans(unary)

        return dilate

    def open(self, unary, is_soft=False, conn_type=8):

        return self.dilate(self.erode(unary, is_soft), is_soft)

    def skel(self, unary, is_soft=False, conn_type=8):

        skel = unary - self.open(unary, is_soft)

        for j in range(self.num_iter*2):
            unary = self.erode(unary, is_soft)
            img1 = self.open(unary, is_soft)
            delta = unary - img1
            skel = skel + delta

        if self.c > 1:
            # 计算第1通道到最后一个通道的和，并取补赋值给第0通道
            skel[:, 0, ...] = 1 - skel[:, 1:self.c, ...].sum(dim=1)

        return skel



class skel_be(torch.nn.Module):
    """
    Class based on PyTorch's Module class to skeletonize two- or three-dimensional input images
    while being fully compatible with PyTorch's autograd automatic differention engine as proposed in [1].

    Attributes:
        propabilistic: a Boolean that indicates whether the input image should be binarized using
                       the reparametrization trick and straight-through estimator.
                       It should always be set to True if non-binary inputs are being provided.
        beta: scale of added logistic noise during the reparametrization trick. If too small, there will not be any learning via
              gradient-based optimization; if too large, the learning is very slow.
        tau: Boltzmann temperature for reparametrization trick.
        simple_point_detection: decides whether simple points should be identified using Boolean characterization of their 26-neighborhood (Boolean) [2]
                                or by checking whether the Euler characteristic changes under their deletion (EulerCharacteristic) [3].
        num_iter: number of iterations that each include one end-point check, eight checks for simple points and eight subsequent deletions.
                  The number of iterations should be tuned to the type of input image.

    [1] Martin J. Menten et al. A skeletonization algorithm for gradient-based optimization.
        Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2023.
    [2] Gilles Bertrand. A boolean characterization of three- dimensional simple points.
        Pattern recognition letters, 17(2):115-124, 1996.
    [3] Steven Lobregt et al. Three-dimensional skeletonization:principle and algorithm.
        IEEE Transactions on pattern analysis and machine intelligence, 2(1):75-77, 1980.
    """

    def __init__(self, probabilistic=True, beta=0.1, tau=1.0, simple_point_detection='Boolean', num_iter=5):

        super(skel_be, self).__init__()

        self.probabilistic = probabilistic
        self.tau = tau
        self.beta = beta

        self.num_iter = num_iter
        self.endpoint_check = self._single_neighbor_check
        if simple_point_detection == 'Boolean':
            self.simple_check = self._boolean_simple_check
        elif simple_point_detection == 'EulerCharacteristic':
            self.simple_check = self._euler_characteristic_simple_check
        else:
            raise Exception()

    def forward(self, img):

        img = self._prepare_input(img)

        if self.probabilistic:
            img = self._stochastic_discretization(img)

        for current_iter in range(self.num_iter):

            # At each iteration create a new map of the end-points
            is_endpoint = self.endpoint_check(img)
            # print(f"image: \n{img[:,:,1,:,:]}")
            # print(f"is_endpoint: \n{1 - is_endpoint[:,:,1,1:7,1:7]}")

            # Sub-iterate through eight different subfields
            x_offsets = [0, 1, 0, 1, 0, 1, 0, 1]
            y_offsets = [0, 0, 1, 1, 0, 0, 1, 1]
            z_offsets = [0, 0, 0, 0, 1, 1, 1, 1]

            for x_offset, y_offset, z_offset in zip(x_offsets, y_offsets, z_offsets):
                # At each sub-iteration detect all simple points and delete all simple points that are not end-points
                is_simple = self.simple_check(img[:, :, x_offset:, y_offset:, z_offset:])
                deletion_candidates = is_simple * (1 - is_endpoint[:, :, x_offset::2, y_offset::2, z_offset::2])
                img[:, :, x_offset::2, y_offset::2, z_offset::2] = torch.min(
                    img[:, :, x_offset::2, y_offset::2, z_offset::2].clone(), 1 - deletion_candidates)
                # print(f"img: \n{img[:,:,1,1:7,1:7]}")

        img = self._prepare_output(img)

        return img

    def _prepare_input(self, img):
        """
        Function to check that the input image is compatible with the subsequent calculations.
        Only two- and three-dimensional images with values between 0 and 1 are supported.
        If the input image is two-dimensional then it is converted into a three-dimensional one for further processing.
        """

        if img.dim() == 5:
            self.expanded_dims = False
        elif img.dim() == 4:
            self.expanded_dims = True
            img = img.unsqueeze(2)
        else:
            raise Exception(
                "Only two-or three-dimensional images (tensor dimensionality of 4 or 5) are supported as input.")

        if img.shape[2] == 2 or img.shape[3] == 2 or img.shape[4] == 2 or img.shape[3] == 1 or img.shape[4] == 1:
            raise Exception()

        if img.min() < 0.0 or img.max() > 1.0:
            raise Exception("Image values must lie between 0 and 1.")

        img = F.pad(img, (1, 1, 1, 1, 1, 1), value=0)

        return img

    def _stochastic_discretization(self, img):
        """
        Function to binarize the image so that it can be processed by our skeletonization method.
        In order to remain compatible with backpropagation we utilize the reparameterization trick and a straight-through estimator.
        """

        alpha = (img + 1e-8) / (1.0 - img + 1e-8)

        uniform_noise = torch.rand_like(img)
        uniform_noise = torch.empty_like(img).uniform_(1e-8, 1 - 1e-8)
        logistic_noise = (torch.log(uniform_noise) - torch.log(1 - uniform_noise))

        img = torch.sigmoid((torch.log(alpha) + logistic_noise * self.beta) / self.tau)
        img = (img.detach() > 0.5).float() - img.detach() + img

        return img

    def _single_neighbor_check(self, img):
        """
        Function that characterizes points as endpoints if they have a single neighbor or no neighbor at all.
        """

        img = F.pad(img, (1, 1, 1, 1, 1, 1))

        # Check that number of ones in twentysix-neighborhood is exactly 0 or 1
        K = torch.tensor([[[1.0, 1.0, 1.0],
                           [1.0, 1.0, 1.0],
                           [1.0, 1.0, 1.0]],
                          [[1.0, 1.0, 1.0],
                           [1.0, 0.0, 1.0],
                           [1.0, 1.0, 1.0]],
                          [[1.0, 1.0, 1.0],
                           [1.0, 1.0, 1.0],
                           [1.0, 1.0, 1.0]]], device=img.device).view(1, 1, 3, 3, 3)

        num_twentysix_neighbors = F.conv3d(img, K)
        condition1 = F.hardtanh(-(num_twentysix_neighbors - 2), min_val=0, max_val=1)  # 1 or fewer neigbors

        return condition1

    def _boolean_simple_check(self, img):
        """
        Function that identifies simple points using Boolean conditions introduced by Bertrand et al. [1].
        Each Boolean conditions can be assessed via convolutions with a limited number of pre-defined kernels.
        It total, four conditions are checked. If any one is fulfilled, the point is deemed simple.

        [1] Gilles Bertrand. A boolean characterization of three- dimensional simple points.
            Pattern recognition letters, 17(2):115-124, 1996.
        """

        img = F.pad(img, (1, 1, 1, 1, 1, 1), value=0)

        # Condition 1: number of zeros in the six-neighborhood is exactly 1
        K_N6 = torch.tensor([[[0.0, 0.0, 0.0],
                              [0.0, 1.0, 0.0],
                              [0.0, 0.0, 0.0]],
                             [[0.0, 1.0, 0.0],
                              [1.0, 0.0, 1.0],
                              [0.0, 1.0, 0.0]],
                             [[0.0, 0.0, 0.0],
                              [0.0, 1.0, 0.0],
                              [0.0, 0.0, 0.0]]], device=img.device).view(1, 1, 3, 3, 3)

        num_six_neighbors = F.conv3d(1 - img, K_N6, stride=2)

        subcondition1a = F.hardtanh(num_six_neighbors, min_val=0, max_val=1)  # 1 or more neighbors
        subcondition1b = F.hardtanh(-(num_six_neighbors - 2), min_val=0, max_val=1)  # 1 or fewer neighbors

        condition1 = subcondition1a * subcondition1b

        # Condition 2: number of ones in twentysix-neighborhood is exactly 1
        K_N26 = torch.tensor([[[1.0, 1.0, 1.0],
                               [1.0, 1.0, 1.0],
                               [1.0, 1.0, 1.0]],
                              [[1.0, 1.0, 1.0],
                               [1.0, 0.0, 1.0],
                               [1.0, 1.0, 1.0]],
                              [[1.0, 1.0, 1.0],
                               [1.0, 1.0, 1.0],
                               [1.0, 1.0, 1.0]]], device=img.device).view(1, 1, 3, 3, 3)

        num_twentysix_neighbors = F.conv3d(img, K_N26, stride=2)

        subcondition2a = F.hardtanh(num_twentysix_neighbors, min_val=0, max_val=1)  # 1 or more neighbors
        subcondition2b = F.hardtanh(-(num_twentysix_neighbors - 2), min_val=0, max_val=1)  # 1 or fewer neigbors

        condition2 = subcondition2a * subcondition2b

        # Condition 3: Number of ones in eighteen-neigborhood exactly 1...
        K_N18 = torch.tensor([[[0.0, 1.0, 0.0],
                               [1.0, 1.0, 1.0],
                               [0.0, 1.0, 0.0]],
                              [[1.0, 1.0, 1.0],
                               [1.0, 0.0, 1.0],
                               [1.0, 1.0, 1.0]],
                              [[0.0, 1.0, 0.0],
                               [1.0, 1.0, 1.0],
                               [0.0, 1.0, 0.0]]], device=img.device).view(1, 1, 3, 3, 3)

        num_eighteen_neighbors = F.conv3d(img, K_N18, stride=2)

        subcondition3a = F.hardtanh(num_eighteen_neighbors, min_val=0, max_val=1)  # 1 or more neighbors
        subcondition3b = F.hardtanh(-(num_eighteen_neighbors - 2), min_val=0, max_val=1)  # 1 or fewer neigbors

        # ... and cell configration B26 does not exist
        K_B26 = torch.tensor([[[1.0, -1.0, 0.0],
                               [-1.0, -1.0, 0.0],
                               [0.0, 0.0, 0.0]],
                              [[-1.0, -1.0, 0.0],
                               [-1.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0]],
                              [[0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0]]], device=img.device).view(1, 1, 3, 3, 3)

        B26_1_present = F.relu(F.conv3d(2.0 * img - 1.0, K_B26, stride=2) - 6)
        B26_2_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[2]), stride=2) - 6)
        B26_3_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[3]), stride=2) - 6)
        B26_4_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[4]), stride=2) - 6)
        B26_5_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[2, 3]), stride=2) - 6)
        B26_6_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[2, 4]), stride=2) - 6)
        B26_7_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[3, 4]), stride=2) - 6)
        B26_8_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[2, 3, 4]), stride=2) - 6)
        num_B26_cells = B26_1_present + B26_2_present + B26_3_present + B26_4_present + B26_5_present + B26_6_present + B26_7_present + B26_8_present

        subcondition3c = F.hardtanh(-(num_B26_cells - 1), min_val=0, max_val=1)

        condition3 = subcondition3a * subcondition3b * subcondition3c

        # Condition 4: cell configuration A6 does not exist...
        K_A6 = torch.tensor([[[0.0, 1.0, 0.0],
                              [1.0, -1.0, 1.0],
                              [0.0, 1.0, 0.0]],
                             [[0.0, 0.0, 0.0],
                              [0.0, 0.0, 0.0],
                              [0.0, 0.0, 0.0]],
                             [[0.0, 0.0, 0.0],
                              [0.0, 0.0, 0.0],
                              [0.0, 0.0, 0.0]]], device=img.device).view(1, 1, 3, 3, 3)

        A6_1_present = F.relu(F.conv3d(2.0 * img - 1.0, K_A6, stride=2) - 4)
        A6_2_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.rot90(K_A6, dims=[2, 3]), stride=2) - 4)
        A6_3_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.rot90(K_A6, dims=[2, 4]), stride=2) - 4)
        A6_4_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_A6, dims=[2]), stride=2) - 4)
        A6_5_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.flip(K_A6, dims=[2]), dims=[2, 3]), stride=2) - 4)
        A6_6_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.flip(K_A6, dims=[2]), dims=[2, 4]), stride=2) - 4)
        num_A6_cells = A6_1_present + A6_2_present + A6_3_present + A6_4_present + A6_5_present + A6_6_present

        subcondition4a = F.hardtanh(-(num_A6_cells - 1), min_val=0, max_val=1)

        # ... and cell configuration B26 does not exist...
        K_B26 = torch.tensor([[[1.0, -1.0, 0.0],
                               [-1.0, -1.0, 0.0],
                               [0.0, 0.0, 0.0]],
                              [[-1.0, -1.0, 0.0],
                               [-1.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0]],
                              [[0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0]]], device=img.device).view(1, 1, 3, 3, 3)

        B26_1_present = F.relu(F.conv3d(2.0 * img - 1.0, K_B26, stride=2) - 6)
        B26_2_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[2]), stride=2) - 6)
        B26_3_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[3]), stride=2) - 6)
        B26_4_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[4]), stride=2) - 6)
        B26_5_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[2, 3]), stride=2) - 6)
        B26_6_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[2, 4]), stride=2) - 6)
        B26_7_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[3, 4]), stride=2) - 6)
        B26_8_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_B26, dims=[2, 3, 4]), stride=2) - 6)
        num_B26_cells = B26_1_present + B26_2_present + B26_3_present + B26_4_present + B26_5_present + B26_6_present + B26_7_present + B26_8_present

        subcondition4b = F.hardtanh(-(num_B26_cells - 1), min_val=0, max_val=1)

        # ... and cell configuration B18 does not exist...
        K_B18 = torch.tensor([[[0.0, 1.0, 0.0],
                               [-1.0, -1.0, -1.0],
                               [0.0, 0.0, 0.0]],
                              [[-1.0, -1.0, -1.0],
                               [-1.0, 0.0, -1.0],
                               [0.0, 0.0, 0.0]],
                              [[0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0]]], device=img.device).view(1, 1, 3, 3, 3)

        B18_1_present = F.relu(F.conv3d(2.0 * img - 1.0, K_B18, stride=2) - 8)
        B18_2_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.rot90(K_B18, dims=[2, 4]), stride=2) - 8)
        B18_3_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.rot90(K_B18, dims=[2, 4], k=2), stride=2) - 8)
        B18_4_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.rot90(K_B18, dims=[2, 4], k=3), stride=2) - 8)
        B18_5_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.rot90(K_B18, dims=[3, 4]), stride=2) - 8)
        B18_6_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.rot90(K_B18, dims=[3, 4]), dims=[2, 4]), stride=2) - 8)
        B18_7_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.rot90(K_B18, dims=[3, 4]), dims=[2, 4], k=2), stride=2) - 8)
        B18_8_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.rot90(K_B18, dims=[3, 4]), dims=[2, 4], k=3), stride=2) - 8)
        B18_9_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.rot90(K_B18, dims=[3, 4], k=2), stride=2) - 8)
        B18_10_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.rot90(K_B18, dims=[3, 4], k=2), dims=[2, 4]), stride=2) - 8)
        B18_11_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.rot90(K_B18, dims=[3, 4], k=2), dims=[2, 4], k=2),
                     stride=2) - 8)
        B18_12_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.rot90(K_B18, dims=[3, 4], k=2), dims=[2, 4], k=3),
                     stride=2) - 8)
        num_B18_cells = B18_1_present + B18_2_present + B18_3_present + B18_4_present + B18_5_present + B18_6_present + B18_7_present + B18_8_present + B18_9_present + B18_10_present + B18_11_present + B18_12_present

        subcondition4c = F.hardtanh(-(num_B18_cells - 1), min_val=0, max_val=1)

        # ... and the number of zeros in the six-neighborhood minus the number of A18 cell configurations plus the number of A26 cell configurations is exactly one
        K_N6 = torch.tensor([[[0.0, 0.0, 0.0],
                              [0.0, 1.0, 0.0],
                              [0.0, 0.0, 0.0]],
                             [[0.0, 1.0, 0.0],
                              [1.0, 0.0, 1.0],
                              [0.0, 1.0, 0.0]],
                             [[0.0, 0.0, 0.0],
                              [0.0, 1.0, 0.0],
                              [0.0, 0.0, 0.0]]], device=img.device).view(1, 1, 3, 3, 3)

        num_six_neighbors = F.conv3d(1 - img, K_N6, stride=2)

        K_A18 = torch.tensor([[[0.0, -1.0, 0.0],
                               [0.0, -1.0, 0.0],
                               [0.0, 0.0, 0.0]],
                              [[0.0, -1.0, 0.0],
                               [0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0]],
                              [[0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0]]], device=img.device).view(1, 1, 3, 3, 3)

        A18_1_present = F.relu(F.conv3d(2.0 * img - 1.0, K_A18, stride=2) - 2)
        A18_2_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.rot90(K_A18, dims=[2, 4]), stride=2) - 2)
        A18_3_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.rot90(K_A18, dims=[2, 4], k=2), stride=2) - 2)
        A18_4_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.rot90(K_A18, dims=[2, 4], k=3), stride=2) - 2)
        A18_5_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.rot90(K_A18, dims=[3, 4]), stride=2) - 2)
        A18_6_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.rot90(K_A18, dims=[3, 4]), dims=[2, 4]), stride=2) - 2)
        A18_7_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.rot90(K_A18, dims=[3, 4]), dims=[2, 4], k=2), stride=2) - 2)
        A18_8_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.rot90(K_A18, dims=[3, 4]), dims=[2, 4], k=3), stride=2) - 2)
        A18_9_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.rot90(K_A18, dims=[3, 4], k=2), stride=2) - 2)
        A18_10_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.rot90(K_A18, dims=[3, 4], k=2), dims=[2, 4]), stride=2) - 2)
        A18_11_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.rot90(K_A18, dims=[3, 4], k=2), dims=[2, 4], k=2),
                     stride=2) - 2)
        A18_12_present = F.relu(
            F.conv3d(2.0 * img - 1.0, torch.rot90(torch.rot90(K_A18, dims=[3, 4], k=2), dims=[2, 4], k=3),
                     stride=2) - 2)
        num_A18_cells = A18_1_present + A18_2_present + A18_3_present + A18_4_present + A18_5_present + A18_6_present + A18_7_present + A18_8_present + A18_9_present + A18_10_present + A18_11_present + A18_12_present

        K_A26 = torch.tensor([[[-1.0, -1.0, 0.0],
                               [-1.0, -1.0, 0.0],
                               [0.0, 0.0, 0.0]],
                              [[-1.0, -1.0, 0.0],
                               [-1.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0]],
                              [[0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0]]], device=img.device).view(1, 1, 3, 3, 3)

        A26_1_present = F.relu(F.conv3d(2.0 * img - 1.0, K_A26, stride=2) - 6)
        A26_2_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_A26, dims=[2]), stride=2) - 6)
        A26_3_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_A26, dims=[3]), stride=2) - 6)
        A26_4_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_A26, dims=[4]), stride=2) - 6)
        A26_5_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_A26, dims=[2, 3]), stride=2) - 6)
        A26_6_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_A26, dims=[2, 4]), stride=2) - 6)
        A26_7_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_A26, dims=[3, 4]), stride=2) - 6)
        A26_8_present = F.relu(F.conv3d(2.0 * img - 1.0, torch.flip(K_A26, dims=[2, 3, 4]), stride=2) - 6)
        num_A26_cells = A26_1_present + A26_2_present + A26_3_present + A26_4_present + A26_5_present + A26_6_present + A26_7_present + A26_8_present

        subcondition4d = F.hardtanh(num_six_neighbors - num_A18_cells + num_A26_cells, min_val=0,
                                    max_val=1)  # 1 or more configurations
        subcondition4e = F.hardtanh(-(num_six_neighbors - num_A18_cells + num_A26_cells - 2), min_val=0,
                                    max_val=1)  # 1 or fewer configurations

        condition4 = subcondition4a * subcondition4b * subcondition4c * subcondition4d * subcondition4e

        # If any of the four conditions is fulfilled the point is simple
        combined = torch.cat([condition1, condition2, condition3, condition4], dim=1)
        is_simple = torch.amax(combined, dim=1, keepdim=True)

        return is_simple

    # Specifically designed to be used with the eight-subfield iterative scheme from above.
    def _euler_characteristic_simple_check(self, img):
        """
        Function that identifies simple points by assessing whether the Euler characteristic changes when deleting it [1].
        In order to calculate the Euler characteristic, the amount of vertices, edges, faces and octants are counted using convolutions with pre-defined kernels.
        The function is meant to be used in combination with the subfield-based iterative scheme employed in the forward function.

        [1] Steven Lobregt et al. Three-dimensional skeletonization:principle and algorithm.
            IEEE Transactions on pattern analysis and machine intelligence, 2(1):75-77, 1980.
        """

        img = F.pad(img, (1, 1, 1, 1, 1, 1), value=0)

        # Create masked version of the image where the center of 26-neighborhoods is changed to zero
        mask = torch.ones_like(img)
        mask[:, :, 1::2, 1::2, 1::2] = 0
        masked_img = img.clone() * mask

        # m = (masked_img != 0) & (masked_img != 1)
        # indices = torch.where(m)
        # print("满足条件的位置索引:", indices)
        # values = masked_img[m]
        # print("满足条件的值:", values)

        # Count vertices
        vertices = F.relu(-(2.0 * img - 1.0))
        num_vertices = F.avg_pool3d(vertices, (3, 3, 3), stride=2) * 27

        masked_vertices = F.relu(-(2.0 * masked_img - 1.0))
        num_masked_vertices = F.avg_pool3d(masked_vertices, (3, 3, 3), stride=2) * 27

        # Count edges
        K_ud_edge = torch.tensor([0.5, 0.5], device=img.device).view(1, 1, 2, 1, 1)
        K_ns_edge = torch.tensor([0.5, 0.5], device=img.device).view(1, 1, 1, 2, 1)
        K_we_edge = torch.tensor([0.5, 0.5], device=img.device).view(1, 1, 1, 1, 2)

        ud_edges = F.relu(F.conv3d(-(2.0 * img - 1.0), K_ud_edge))
        num_ud_edges = F.avg_pool3d(ud_edges, (2, 3, 3), stride=2) * 18
        ns_edges = F.relu(F.conv3d(-(2.0 * img - 1.0), K_ns_edge))
        num_ns_edges = F.avg_pool3d(ns_edges, (3, 2, 3), stride=2) * 18
        we_edges = F.relu(F.conv3d(-(2.0 * img - 1.0), K_we_edge))
        num_we_edges = F.avg_pool3d(we_edges, (3, 3, 2), stride=2) * 18
        num_edges = num_ud_edges + num_ns_edges + num_we_edges

        masked_ud_edges = F.relu(F.conv3d(-(2.0 * masked_img - 1.0), K_ud_edge))
        num_masked_ud_edges = F.avg_pool3d(masked_ud_edges, (2, 3, 3), stride=2) * 18
        masked_ns_edges = F.relu(F.conv3d(-(2.0 * masked_img - 1.0), K_ns_edge))
        num_masked_ns_edges = F.avg_pool3d(masked_ns_edges, (3, 2, 3), stride=2) * 18
        masked_we_edges = F.relu(F.conv3d(-(2.0 * masked_img - 1.0), K_we_edge))
        num_masked_we_edges = F.avg_pool3d(masked_we_edges, (3, 3, 2), stride=2) * 18
        num_masked_edges = num_masked_ud_edges + num_masked_ns_edges + num_masked_we_edges

        # Count faces
        K_ud_face = torch.tensor([[0.25, 0.25], [0.25, 0.25]], device=img.device).view(1, 1, 1, 2, 2)
        K_ns_face = torch.tensor([[0.25, 0.25], [0.25, 0.25]], device=img.device).view(1, 1, 2, 1, 2)
        K_we_face = torch.tensor([[0.25, 0.25], [0.25, 0.25]], device=img.device).view(1, 1, 2, 2, 1)

        ud_faces = F.relu(F.conv3d(-(2.0 * img - 1.0), K_ud_face) - 0.5) * 2
        num_ud_faces = F.avg_pool3d(ud_faces, (3, 2, 2), stride=2) * 12
        ns_faces = F.relu(F.conv3d(-(2.0 * img - 1.0), K_ns_face) - 0.5) * 2
        num_ns_faces = F.avg_pool3d(ns_faces, (2, 3, 2), stride=2) * 12
        we_faces = F.relu(F.conv3d(-(2.0 * img - 1.0), K_we_face) - 0.5) * 2
        num_we_faces = F.avg_pool3d(we_faces, (2, 2, 3), stride=2) * 12
        num_faces = num_ud_faces + num_ns_faces + num_we_faces

        masked_ud_faces = F.relu(F.conv3d(-(2.0 * masked_img - 1.0), K_ud_face) - 0.5) * 2
        num_masked_ud_faces = F.avg_pool3d(masked_ud_faces, (3, 2, 2), stride=2) * 12
        masked_ns_faces = F.relu(F.conv3d(-(2.0 * masked_img - 1.0), K_ns_face) - 0.5) * 2
        num_masked_ns_faces = F.avg_pool3d(masked_ns_faces, (2, 3, 2), stride=2) * 12
        masked_we_faces = F.relu(F.conv3d(-(2.0 * masked_img - 1.0), K_we_face) - 0.5) * 2
        num_masked_we_faces = F.avg_pool3d(masked_we_faces, (2, 2, 3), stride=2) * 12
        num_masked_faces = num_masked_ud_faces + num_masked_ns_faces + num_masked_we_faces

        # Count octants
        K_octants = torch.tensor([[[0.125, 0.125], [0.125, 0.125]], [[0.125, 0.125], [0.125, 0.125]]],
                                 device=img.device).view(1, 1, 2, 2, 2)

        octants = F.relu(F.conv3d(-(2.0 * img - 1.0), K_octants) - 0.75) * 4
        num_octants = F.avg_pool3d(octants, (2, 2, 2), stride=2) * 8

        masked_octants = F.relu(F.conv3d(-(2.0 * masked_img - 1.0), K_octants) - 0.75) * 4
        num_masked_octants = F.avg_pool3d(masked_octants, (2, 2, 2), stride=2) * 8

        # Combined number of vertices, edges, faces and octants to calculate the euler characteristic
        euler_characteristic = num_vertices - num_edges + num_faces - num_octants
        masked_euler_characteristic = num_masked_vertices - num_masked_edges + num_masked_faces - num_masked_octants

        # If the Euler characteristic is unchanged after switching a point from 1 to 0 this indicates that the point is simple
        euler_change = F.hardtanh(torch.abs(masked_euler_characteristic - euler_characteristic), min_val=0, max_val=1)
        is_simple = 1 - euler_change
        is_simple = (is_simple.detach() > 0.5).float() - is_simple.detach() + is_simple

        return is_simple

    def _prepare_output(self, img):
        """
        Function that removes the padding and dimensions added by _prepare_input function.
        """

        img = img[:, :, 1:-1, 1:-1, 1:-1]

        if self.expanded_dims:
            img = torch.squeeze(img, dim=2)

        return img


if __name__ == '__main__':
    device = 'cpu'
    num_classes = 1
    u = torch.ones((1, num_classes, 5, 5))
    # u[0, 0, 2, 2] = 0
    # u[0, 0, 0, 1] = 0.
    # u[0, 0, 0, 2] = 1
    # u[0, 0, 1, 0] = 0
    # u[0, 0, 1, 1] = 1
    # u[0, 0, 1, 2] = 0
    # u[0, 0, 0, 0:5] = 0
    # u[0, 0, 5, 0:5] = 0
    # u[0, 0, 0:5, 5] = 0
    # u[0, 0, 0:5, 0] = 0

    sp = Skel_type(3, device, num_classes, 1, 's')

    print(u)
    # sk = skel_be(probabilistic=False, simple_point_detection='EulerCharacteristic', num_iter=5)
    # sp = SimplepointLayer(1, device, 1, 5)
    # e1 = sk.endpoint_check(u)
    # e2 = sp.is_edgepoint(u)
    # print(e1)
    # print(e2)
    r1 = sp(u)
    # r2 = sp(u)
    # r2 = torch.clamp(r2, 0, 1)
    # print(r1)
    print(torch.round(r1))
