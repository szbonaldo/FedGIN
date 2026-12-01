from types import MethodType

import torch
import torch.nn as nn
from .all_models import get_model, modify_last_layer


def _feature_logits_forward(self, *inputs, **kwargs):
    """Accept stock torchvision and already-patched (features, logits) models.

    Capture classifier inputs only during this forward call. No feature tensor is
    stored on the module, so deepcopy and state_dict keys remain unchanged.
    """
    classifier = dict(self.named_modules())[self._feature_classifier_name]
    features = []
    handle = classifier.register_forward_pre_hook(lambda module, args: features.append(args[0]))
    try:
        output = type(self).forward(self, *inputs, **kwargs)
    finally:
        handle.remove()
    if isinstance(output, (tuple, list)):
        if len(output) != 2:
            raise ValueError('Expected model output (features, logits).')
        return output
    if not isinstance(output, torch.Tensor) or not features:
        raise ValueError('Cannot identify classifier features and logits.')
    return features[-1], output


def build_model(args):
    # Preserve all parameter names and the original backbone/classifier.
    model = get_model(args.model, args.pretrained)
    model, classifier = modify_last_layer(args.model, model, args.n_classes)
    model._feature_classifier_name = next(name for name, module in model.named_modules()
                                         if module is classifier)
    model.forward = MethodType(_feature_logits_forward, model)
    return model
