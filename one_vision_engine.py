"""One Vision: what the nets see, put to work.

``AirReader`` runs the haze net on whatever processor is there: the Neural
Engine through Core ML, or PyTorch.  ``NetAtmosphere`` takes its answers in
place of the measurements of ``clear_air_atmosphere`` and keeps everything that
follows the camera there.  ``SeeingAir`` is Clear Air with that atmosphere: the
picture is made from the decoded pixels exactly as before.
"""
import math

import cv2
import numpy as np
import torch

import clear_air_atmosphere as sky_and_air
from clear_air_atmosphere import AirEstimate, Atmosphere, WAVELENGTH_BGR, _dilate, _erode
from clear_air_engine import ClearAir
from one_vision_air import SIZE, AirNet


class AirReader:
    def __init__(self, path, device='cpu'):
        self.device = torch.device(device)
        net = AirNet()
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['net'])
        self.net = net.eval().to(self.device)

    @torch.inference_mode()
    def read(self, small):
        """uint8 blue-green-red picture -> veil, sky, and the five numbers."""
        if small.shape[:2] != SIZE:
            small = cv2.resize(small, SIZE[::-1], interpolation=cv2.INTER_AREA)
        small = np.pad(small, ((1, 1), (0, 0), (0, 0)), mode='edge')
        x = torch.from_numpy(small).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        maps, value = self.net(x)
        maps = maps[0].float().cpu().numpy()
        return maps[0], maps[1], value[0, :, 0, 0].float().cpu().numpy()


class NetAtmosphere(Atmosphere):
    def __init__(self, reader, every=1, cap=True, **options):
        self.reader, self.cap = reader, cap
        self.seen = None
        super().__init__(every=every, **options)

    def _globals(self, cells):
        veil, sky, value = self.reader.read(cells.small)
        h, w = cells.shape
        self.seen = cv2.resize(veil, (w, h), interpolation=cv2.INTER_LINEAR)
        sky = np.clip(cv2.resize(sky, (w, h), interpolation=cv2.INTER_LINEAR) * 1.1 - 0.05, 0.0, 1.0).astype(np.float32)
        if (sky > 0.5).mean() < 0.01:
            sky[:] = 0.0
        light = math.exp(value[0]) * np.exp(np.array([value[1], 0.0, value[2]], np.float64))
        return dict(airlight=np.maximum(light, 0.01), alpha=float(np.clip(value[3], 0.0, 2.5)),
                    plane=np.array([50.0, 0.0, 0.0]), error=0.0, sky=sky, sky_conf=float(sky.any()), notes=[],
                    trusted=1.0, lost=0.0, held=float(value[4]))

    def _veil(self, cells, s):
        gamma = ((WAVELENGTH_BGR[1] / WAVELENGTH_BGR) ** s['alpha']).astype(np.float32)
        A = np.asarray(s['airlight'], np.float32)
        veil = self.seen
        fraction = np.clip(cells.dark / A, 0.0, 0.985)
        most = 1.0 - np.exp(-(-np.log1p(-fraction) / gamma).min(-1))
        if self.cap:
            # Air never adds more light than the darkest things around show.
            veil = np.minimum(veil, _dilate(_erode(most, 1), 2))
        sky, above = s['sky'], 0.0
        if (sky > 0.9).sum() >= 50:
            above = 0.5 * float(np.quantile(most[sky > 0.9], 0.05))
        veil = np.clip(veil * (1.0 - sky) + above * sky, 0.0, sky_and_air.MAX_VEIL).astype(np.float32)
        ground = sky <= 0.02
        if ground.sum() < 50:
            ground = np.ones_like(ground)
        tau = tuple(float(v) for v in np.percentile(-np.log1p(-veil[ground]), (10, 90)))
        return AirEstimate(A, float(s['alpha']), gamma, np.array(s['plane']), veil, (cells.mean[..., 1] / A[1]).astype(np.float32),
                           sky, np.zeros((*veil.shape, 3), np.float32), float(sky.mean()), tau, 0.0, None, True, [],
                           held=s['held'])


class SeeingAir(ClearAir):
    def __init__(self, weights, device='auto', cap=True, **options):
        super().__init__(device, **options)
        self.atmosphere = NetAtmosphere(AirReader(weights, self.device), cap=cap, settle=options.get('settle', 1.0))
        self.reset()
