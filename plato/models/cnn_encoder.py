"""
A factory that generates fully convolutional neural network encoder.

The fully convolutional neural network used as the encoder in this implementation
is the backbone part of a model.

This encoder is solely capable of extracting features from the input sample.
Generally, in the context of classification tasks, this encoder has to cooperate
with the classification head to make the prediction.

Besides, the 'AdaptiveAvgPool2d' layer is included to support extracting
features with fixed dimensions.

"""

from torch import nn

from plato.config import Config
from plato.models.lenet5 import Model as lenet5_model
from plato.models.vgg import Model as vgg_model
from plato.registry import check_package


class TruncatedLeNetModel(nn.Module):
    """The truncated LeNet-5 model."""

    def __init__(self, defined_lenet5_model):
        super().__init__()
        self.model = defined_lenet5_model
        self.model.fc4 = nn.Identity()
        self.model.relu4 = nn.Identity()
        self.model.fc5 = nn.Identity()

    def forward(self, samples):
        """Forward to specific layer (cut)_layer) of LeNet5."""
        self.model.cut_layer = "flatten"
        return self.model.forward_to(samples)


class Model:
    """The encoder obtained by removing the final
    fully-connected blocks of the required model.
    """

    # pylint:disable=too-few-public-methods
    @staticmethod
    def get(
        model_name: str | None = None, *, datasource: str | None = None, **_: object
    ) -> nn.Module:
        """Returns an encoder that is a fully CNN block."""

        # as the final fully-connected layer will be removed
        # the number of classes can be the randomly value
        # thus, set it to be constant value 10.
        num_classes = 10

        configured_name = (
            model_name
            if model_name is not None
            else getattr(getattr(Config(), "trainer", None), "model_name", None)
        )
        if not isinstance(configured_name, str) or not configured_name:
            raise ValueError(
                "A valid model_name must be provided to build the encoder."
            )

        normalized_name = configured_name.lower()
        encode_output_dim = None

        if normalized_name == "lenet5":
            model = lenet5_model(num_classes=num_classes)
            # get encoding dimensions
            #   i.e., the output dim of the encoder
            encode_output_dim = model.fc4.in_features
            encoder = TruncatedLeNetModel(model)

        elif "vgg" in normalized_name:
            encoder = vgg_model.get(model_name=configured_name, num_classes=num_classes)
            # get encoding dimensions
            #   i.e., the output dim of the encoder
            encode_output_dim = encoder.fc.in_features
            encoder.fc = nn.Identity()

        elif "resnet" in normalized_name:
            check_package("torchvision")
            import torchvision

            resnets = {
                "resnet_18": torchvision.models.resnet18,
                "resnet18": torchvision.models.resnet18,
                "resnet_50": torchvision.models.resnet50,
                "resnet50": torchvision.models.resnet50,
            }

            resnet_key = normalized_name
            if resnet_key not in resnets:
                raise ValueError(f"Unsupported ResNet encoder: {configured_name}")

            encoder = resnets[resnet_key](weights=None, num_classes=num_classes)

            if datasource is None:
                # Loading unrelated models should not import every data provider.
                from plato.datasources.registry import get_dataset_name

                params = getattr(Config(), "parameters", {}).get("encoder") or {}
                datasource = params.get("datasource") or get_dataset_name()
            if datasource.upper() in {"CIFAR10", "CIFAR100"}:
                # Keep the 32x32 resolution through the stem (SimCLR, Appendix B.9).
                encoder.conv1 = nn.Conv2d(
                    3, 64, kernel_size=3, stride=1, padding=1, bias=False
                )
                encoder.maxpool = nn.Identity()

            # get encoding dimensions
            #   i.e., the output dim of the encoder
            encode_output_dim = encoder.fc.in_features
            encoder.fc = nn.Identity()

        else:
            raise ValueError(f"Unsupported encoder model: {configured_name}")

        if encode_output_dim is None:
            raise RuntimeError("Failed to determine encoder output dimension.")

        setattr(encoder, "encoding_dim", int(encode_output_dim))

        return encoder
