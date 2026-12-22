
import csv
import random
from pathlib import Path
from itertools import combinations
from collections import Counter, defaultdict
from datetime import datetime


DATASET_PATH = Path.home() / "OneDrive" / "Masaüstü" / "Database"
OUTPUT_PATH = Path(__file__).resolve().parent / "pairs.csv"


# 1. DataSample Class

class DataSample:

    def __init__(self, image, writerId, content=None,
                 length=None, emotionalState=None):

        self.image = Path(image)
        self.writerId = writerId
        self.content = content
        self.length = length
        self.emotionalState = emotionalState

    def getImage(self):
        return self.image

    def getWriterId(self):
        return self.writerId


# 2. VerificationPair Class

class VerificationPair:

    def __init__(self, sampleA, sampleB, groundTruth):

        if sampleA.image == sampleB.image:
            raise ValueError(
                "A pair must contain two different images."
            )

        if (sampleA.writerId == sampleB.writerId) != groundTruth:
            raise ValueError("Incorrect ground truth.")

        self.sampleA = sampleA
        self.sampleB = sampleB
        self.groundTruth = groundTruth

    def getImages(self):

        return [
            self.sampleA.getImage(),
            self.sampleB.getImage()
        ]

    def isSameWriter(self):

        return self.groundTruth

    def pairKey(self):

        return frozenset(self.getImages())


# 3. Dataset Class

class Dataset:

    def __init__(self, name, samples=None):

        self.name = name
        self.samples = list(samples) if samples is not None else []

    # Add a handwriting sample

    def addSample(self, image, writerId, content=None,
                  length=None, emotionalState=None):

        sample = DataSample(
            image,
            writerId,
            content,
            length,
            emotionalState
        )

        self.samples.append(sample)

    # Load fixed handwriting images

    def loadDataset(self, datasetPath):

        datasetPath = Path(datasetPath)

        if not datasetPath.is_dir():

            raise FileNotFoundError(
                f"Database folder not found: {datasetPath}"
            )

        self.samples.clear()

        folders = sorted(
            p for p in datasetPath.iterdir()
            if p.is_dir()
        )

        if len(folders) != 134:

            raise ValueError(
                f"Expected 134 participants, found {len(folders)}."
            )

        for participant in folders:

            # Find handwriting folders

            handwritingFolders = sorted(
                [
                    p for p in participant.iterdir()
                    if p.is_dir()
                    and p.name.startswith("EA_HW-")
                ],
                key=lambda p: datetime.strptime(
                    p.name[6:], "%d-%m-%Y-%H-%M-%S"
                )
            )

            if not handwritingFolders:

                raise ValueError(
                    f"No handwriting folder: {participant.name}"
                )

            # Select the earliest handwriting folder

            selectedFolder = handwritingFolders[0]

            if len(handwritingFolders) > 1:

                print(
                    f"{participant.name}: "
                    f"Selected {selectedFolder.name}"
                )

            # Load only fixed handwriting images

            for name in ("EA_HW1", "EA_HW2", "EA_HW3"):

                matches = [
                    p for p in selectedFolder.glob(f"{name}.*")
                    if p.is_file()
                    and p.suffix.lower() in {
                        ".jpg", ".jpeg", ".png",
                        ".bmp", ".tif", ".tiff"
                    }
                ]

                if len(matches) != 1:

                    raise ValueError(
                        f"Missing or duplicate: "
                        f"{participant.name}/{name}"
                    )

                self.addSample(
                    matches[0],
                    participant.name
                )

    # Generate genuine and impostor pairs

    def generatePairs(self, seed=42):

        rng = random.Random(seed)

        writers = defaultdict(list)

        for sample in self.samples:

            writers[sample.writerId].append(sample)

        if len(writers) != 134 or any(
            len(s) != 3 for s in writers.values()
        ):

            raise ValueError(
                "Expected 134 writers with 3 images each."
            )

        # Generate genuine pairs

        genuine = []

        for samples in writers.values():

            for sampleA, sampleB in combinations(samples, 2):

                pair = VerificationPair(
                    sampleA,
                    sampleB,
                    True
                )

                genuine.append(pair)

        # Generate impostor pairs

        impostor = []
        used = set()

        # Two rounds: 201 pairs in each round

        for roundNumber in range(2):

            for attempt in range(10000):

                shuffled = self.samples.copy()

                rng.shuffle(shuffled)

                candidates = []

                for sampleA, sampleB in zip(
                    shuffled[::2],
                    shuffled[1::2]
                ):

                    # Reject same-writer pairs

                    if sampleA.writerId == sampleB.writerId:
                        break

                    pair = VerificationPair(
                        sampleA,
                        sampleB,
                        False
                    )

                    # Reject duplicate pairs

                    if pair.pairKey() in used:
                        break

                    candidates.append(pair)

                else:

                    impostor.extend(candidates)

                    used.update(
                        pair.pairKey()
                        for pair in candidates
                    )

                    break

            else:

                raise RuntimeError(
                    "Could not generate valid impostor pairs."
                )

        # Validate generated pairs

        self.validatePairs(genuine, impostor)

        # Combine and shuffle all pairs

        pairs = genuine + impostor

        rng.shuffle(pairs)

        return pairs

    # Validate pairs

    def validatePairs(self, genuine, impostor):

        expected = Counter({
            sample.image: 2
            for sample in self.samples
        })

        if len(expected) != 402:

            raise ValueError(
                "Expected 402 unique images."
            )

        keys = set()

        for group, label in (
            (genuine, True),
            (impostor, False)
        ):

            if len(group) != 402:

                raise ValueError(
                    "Incorrect pair count."
                )

            counts = Counter()

            for pair in group:

                if (
                    pair.groundTruth != label
                    or pair.pairKey() in keys
                ):

                    raise ValueError(
                        "Incorrect label or duplicate pair."
                    )

                keys.add(pair.pairKey())

                counts.update(pair.getImages())

            if counts != expected:

                raise ValueError(
                    "Incorrect image usage."
                )


# 4. Save pairs to CSV

def savePairs(pairs, datasetPath, outputPath):

    with open(
        outputPath,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "pair_id",
            "image1",
            "image2",
            "writer1",
            "writer2",
            "pair_type",
            "ground_truth"
        ])

        for pairId, pair in enumerate(pairs, 1):

            sampleA = pair.sampleA
            sampleB = pair.sampleB

            writer.writerow([
                pairId,

                sampleA.image.relative_to(
                    datasetPath
                ).as_posix(),

                sampleB.image.relative_to(
                    datasetPath
                ).as_posix(),

                sampleA.writerId,

                sampleB.writerId,

                "Genuine" if pair.groundTruth else "Impostor",

                int(pair.groundTruth)
            ])


# 5. Main Program

if __name__ == "__main__":

    dataset = Dataset("Fixed Handwriting")

    dataset.loadDataset(DATASET_PATH)

    pairs = dataset.generatePairs()

    savePairs(
        pairs,
        DATASET_PATH,
        OUTPUT_PATH
    )

    print("All validation checks passed.")

    print(
        "Participants:",
        len(set(sample.writerId for sample in dataset.samples))
    )

    print("Total images:", len(dataset.samples))

    print(
        "Genuine pairs:",
        sum(pair.groundTruth for pair in pairs)
    )

    print(
        "Impostor pairs:",
        sum(not pair.groundTruth for pair in pairs)
    )

    print("Total pairs:", len(pairs))

    print("CSV saved to:", OUTPUT_PATH)
