"""The consent text shown before anything is recorded, and the SUS questions."""

from __future__ import annotations

#: Change the version whenever the text changes: it is stored with every consent.
CONSENT_VERSION = "1"

CONSENT_TEXT = """\
FACEKEY STUDY: CONSENT TO RECORDING

What is recorded
  Video of your face (no sound) while you follow instructions such as "Smile".
  Optional information about yourself, only if you choose to give it.

What it is used for
  Only to measure how well the FaceKey research prototype works. The results are
  published as statistics; no image of you is published.

Where it is kept
  On this research computer only, under a code instead of your name. The videos are
  NOT encrypted. They are deleted when the study is over.

Your rights
  Taking part is voluntary. You can stop at any time, ask for a recording to be discarded
  before it is saved, and later have everything deleted by naming your code. Numbers
  in statistics that were already published cannot be changed afterwards.
"""

ATTACKS_QUESTION = (
    "OPTIONAL: may photos, videos or a mask of you be used to try to fool the system?"
)
DEEPFAKE_QUESTION = (
    "OPTIONAL: may an artificial video (deepfake) of you be made and used for this test? "
    "It is deleted right after the evaluation."
)

#: System Usability Scale (Brooke, 1996).
SUS_QUESTIONS = (
    "I think that I would like to use this system frequently.",
    "I found the system unnecessarily complex.",
    "I thought the system was easy to use.",
    "I think that I would need the support of a technical person to be able to use this system.",
    "I found the various functions in this system were well integrated.",
    "I thought there was too much inconsistency in this system.",
    "I would imagine that most people would learn to use this system very quickly.",
    "I found the system very cumbersome to use.",
    "I felt very confident using the system.",
    "I needed to learn a lot of things before I could get going with this system.",
)
