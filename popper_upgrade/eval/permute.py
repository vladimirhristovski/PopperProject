from popper.utils import CustomDataLoader

from popper_upgrade.answers.describe import describe_tables
from popper_upgrade.answers.items import ANSWER_TABLES


def _answer_description(loader):
    answers = {
        name: loader.table_dict[f"df_{name}"] for name in ANSWER_TABLES.values() if f"df_{name}" in loader.table_dict
    }
    return describe_tables({name: frame for name, frame in answers.items() if frame is not None})


def custom_factory(data_dir, permutable, seed):
    def build():
        loader = CustomDataLoader(data_folder=data_dir, random_seed=0 if seed is None else seed)
        if seed is not None:
            for table, columns in permutable.items():
                loader.permute_columns(table, list(columns))
            loader.data_desc = loader._generate_data_description()
        extra = _answer_description(loader)
        if extra:
            loader.data_desc = loader.data_desc.rstrip("\n") + "\n\n" + extra
        return loader

    return build
