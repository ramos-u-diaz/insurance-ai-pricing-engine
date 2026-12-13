import pytest

from deploy.config import load_config
from deploy.endpoint import latest_approved, model_data_url, resource_names


class FakeSageMaker:
    def __init__(self, summaries):
        self._summaries = summaries
        self.described = None

    def list_model_packages(self, **kwargs):
        assert kwargs["ModelApprovalStatus"] == "Approved"  # only approved versions are deployable
        return {"ModelPackageSummaryList": self._summaries}

    def describe_model_package(self, ModelPackageName):
        self.described = ModelPackageName
        return {
            "ModelPackageVersion": int(ModelPackageName[-1]),
            "ModelApprovalStatus": "Approved",
            "InferenceSpecification": {"Containers": [{"ModelDataUrl": "s3://b/model.tar.gz"}]},
        }


def summaries(*versions):
    return [{"ModelPackageVersion": v, "ModelPackageArn": f"arn:pkg/G/{v}"} for v in versions]


def test_picks_newest_approved_version():
    sm = FakeSageMaker(summaries(3, 2))
    assert latest_approved(sm, "G")["ModelPackageVersion"] == 3


def test_can_pick_a_specific_version():
    sm = FakeSageMaker(summaries(3, 2))
    assert latest_approved(sm, "G", version=2)["ModelPackageVersion"] == 2


def test_refuses_when_nothing_is_approved():
    with pytest.raises(SystemExit):
        latest_approved(FakeSageMaker([]), "G")
    with pytest.raises(SystemExit):
        latest_approved(FakeSageMaker(summaries(3)), "G", version=9)


def test_model_data_url_comes_from_the_registry_entry():
    assert model_data_url(FakeSageMaker(summaries(2)).describe_model_package("arn/2")) == (
        "s3://b/model.tar.gz")


def test_resource_names_are_unique_per_version_and_time():
    cfg = load_config(account_id="123456789012")
    assert resource_names(cfg, 2, "t1") != resource_names(cfg, 2, "t2")
    assert resource_names(cfg, 2, "t1")[0].startswith(cfg.endpoint_name)
