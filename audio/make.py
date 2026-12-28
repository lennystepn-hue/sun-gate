# make.py vo|sfx|music [names]: voice, sounds and score by ElevenLabs (costs money, needs ELEVENLABS_API_KEY in the environment). the raw sounds are not part of this repository
import os, sys, json, base64, subprocess, urllib.request, urllib.error

os.chdir(os.path.dirname(os.path.abspath(__file__)))
[os.makedirs(d, exist_ok=True) for d in ("vo", "sfx", "music")]
K = os.environ["ELEVENLABS_API_KEY"]
API = "https://api.elevenlabs.io/v1/"


def call(p, body=None, t=580):
    rq = urllib.request.Request(
        API + p,
        data=json.dumps(body).encode() if body else None,
        headers={"xi-api-key": K, "Content-Type": "application/json"},
    )
    try:
        return urllib.request.urlopen(rq, timeout=t).read()
    except urllib.error.HTTPError as e:
        print(p.split("?")[0], "HTTP", e.code, e.read()[:700].decode("utf-8", "replace"))
        sys.exit(1)


def put(o, b, ch="2"):
    open(o + ".mp3", "wb").write(b)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", o + ".mp3", "-ar", "48000", "-ac", ch, o + ".wav"])


W = sys.argv[1]
only = sys.argv[2:]
if W == "vo":
    vid = [v for v in json.loads(call("voices?show_legacy=false"))["voices"] if "jack" in v["name"].lower()][0][
        "voice_id"
    ]
    tot = 0
    L = {
        "a": ("What if...", "[softly, full of wonder]", 0.5),
        "b": ("we could generate anything... we ever dreamed of?", "[softly, full of wonder, building]", 0.5),
        "c": ("Oh... wait.", "[softly, a knowing smile]", 0.5),
        "d": ("We can.", "[quiet, warm, certain]", 0.5),
    }
    for k, (t, d, st) in L.items():
        for take in (1, 2, 3):
            if (only and k not in only) or os.path.exists(f"vo/{k}{take}.wav"):
                continue
            r = json.loads(
                call(
                    f"text-to-speech/{vid}/with-timestamps?output_format=mp3_44100_128",
                    {
                        "text": f"{d} {t}",
                        "model_id": "eleven_v3",
                        "seed": 300 + take,
                        "voice_settings": {"stability": st, "similarity_boost": 0.8},
                    },
                )
            )
            put(f"vo/{k}{take}", base64.b64decode(r["audio_base64"]), "1")
            json.dump(r.get("alignment"), open(f"vo/{k}{take}.json", "w"))
            tot += len(t) + len(d)
            print(k, take, flush=True)
    print("characters", tot)
if W == "sfx":
    L = {
        "under": (
            12,
            True,
            "Deep underwater ambience in a cold mountain lake, muffled low rumble, slow bubbles, immersive, no music",
        ),
        "whale": (
            9,
            False,
            "A single humpback whale singing far away underwater, long haunting echoing call, deep ocean, no music",
        ),
        "breach": (
            4,
            False,
            "Bursting up out of deep water into open air at high speed, huge splash, water pouring off, spray falling back on the surface, cinematic, close",
        ),
        "plunge": (
            4,
            False,
            "Diving into the sea at high speed, massive splash, then instantly muffled underwater with a rush of bubbles, cinematic",
        ),
        "birds": (
            14,
            True,
            "Dawn chorus in a wild mountain pine forest, many songbirds singing, clear and lively, light echo from the valley, no music",
        ),
        "raven": (
            5,
            False,
            "Two ravens calling in a misty mountain forest, deep croaks echoing off the cliffs, no music",
        ),
        "elk": (
            7,
            False,
            "A bull elk bugling in a misty mountain valley at dawn, long rising call with a big natural echo, no music",
        ),
        "wood": (4, False, "A woodpecker drumming on a hollow pine tree, echo through the forest, no music"),
        "owl": (5, False, "A great owl hooting twice in a quiet dark forest, soft echo, no music"),
        "wolf": (
            8,
            False,
            "A lone wolf howling far away in the mountains at dawn, answered by another, long natural reverb, no music",
        ),
        "eagle": (5, False, "An eagle screaming once high above the clouds, wide open air, long echo, no music"),
        "flock": (
            5,
            False,
            "A flock of large birds taking off from a cliff at once, many beating wings rushing past close, calls, no music",
        ),
    }
    L.update(
        {
            "wind": (
                16,
                True,
                "Fast air rushing past at high speed over open water, smooth powerful wind, cinematic, wide stereo, no music",
            ),
            "lake": (
                12,
                True,
                "Flying very low and fast over a calm mountain lake at dawn, soft water ripples and light spray, distant loon call, air rushing, cinematic nature recording, no music",
            ),
            "trees": (
                10,
                True,
                "Rapid whooshes of tall pine trees passing close on both sides at high speed, deep airy whoosh after whoosh, cinematic, no music",
            ),
            "cave": (
                6,
                False,
                "Flying fast through a huge stone tunnel, deep hollow roaring resonance, reverberating air pressure, then suddenly opening into free air, cinematic",
            ),
            "burst": (
                6,
                False,
                "Massive cinematic impact with deep sub boom and a huge airy whoosh, bursting out of a mountain into endless open sky, long shining reverb tail",
            ),
            "riser": (
                7,
                False,
                "Cinematic tension riser, low rumble growing into a rushing wind, ends abruptly in silence",
            ),
            "cloud": (
                8,
                False,
                "Diving at high speed through thick clouds, muffled rushing air, soft pressure change, deep whoosh, cinematic",
            ),
            "sea": (
                14,
                True,
                "Skimming just above gentle ocean waves at sunrise, water swells, light splashes, soft wind, wide cinematic recording, no music, no birds",
            ),
            "gull": (8, False, "A few distant seabirds calling above high sea cliffs, echo, wide open air, no music"),
        }
    )
    tot = 0
    for k, (d, lp, t) in L.items():
        if (only and k not in only) or os.path.exists(f"sfx/{k}.wav"):
            continue
        put(
            f"sfx/{k}",
            call(
                "sound-generation?output_format=mp3_44100_128",
                {
                    "text": t,
                    "duration_seconds": d,
                    "prompt_influence": 0.55,
                    "loop": lp,
                    "model_id": "eleven_text_to_sound_v2",
                },
            ),
        )
        tot += d
        print(k, d, "s", flush=True)
    print("seconds", tot, "about", round(tot / 60 * 0.12, 2), "$")
if W == "music":
    NO = [
        "lyrics",
        "singing words",
        "spoken word",
        "EDM",
        "dubstep",
        "pop",
        "cheerful",
        "jazz",
        "chimes",
        "glockenspiel",
        "sound effects",
        "lo-fi",
        "generic",
        "elevator music",
    ]
    ST = {
        "orgel": (
            [
                "epic cinematic film score",
                "enormous cathedral pipe organ",
                "96 BPM",
                "D minor turning to D major",
                "space epic, sublime, overwhelming",
            ],
            "pipe organ arpeggios",
            "gigantic pipe organ chords with full orchestra and brass, the ground shakes",
        ),
        "stimme": (
            [
                "epic cinematic film score",
                "88 BPM",
                "E minor",
                "hybrid orchestral trailer score",
                "raw, emotional, unforgettable",
            ],
            "a haunting solo female voice, wordless, over pulsing low strings",
            "the wordless female voice soars over full orchestra, massive taiko drums and deep brass",
        ),
        "nordisch": (
            ["epic nordic cinematic score", "92 BPM", "C minor", "ancient, wild, heroic"],
            "deep frame drums, bowed lyre and low male choir humming",
            "huge war drums, roaring horns, full choir and strings, heroic nordic theme",
        ),
    }
    for n, (B, small, big) in ST.items():
        if only and n not in only:
            continue
        c = lambda label, ms, *y, no=(): {
            "text": f"[{label}]",
            "duration_ms": ms,
            "positive_styles": list(y) + B,
            "negative_styles": NO + list(no),
            "context_adherence": "high",
        }
        P = {
            "chunks": [
                c(
                    "Out of the water",
                    5400,
                    "starts at once with one huge radiant chord, like breaking into the light",
                    "then opens wide in awe",
                    small,
                ),
                c(
                    "Forest and climb",
                    13900,
                    small,
                    "driving ostinato, relentless forward motion",
                    "grows bar by bar, drums join, tension keeps rising",
                    "ends on a huge unresolved swell",
                ),
                c(
                    "Inside the mountain",
                    3000,
                    "sudden total stop, only a faint echo dies away, silence",
                    no=["melody", "percussion", "strings", "drums"],
                ),
                c(
                    "Above the clouds",
                    9100,
                    "gigantic climax from the first beat, the loudest moment",
                    big,
                    "a simple, heroic, unforgettable melody",
                    "pure goosebumps, euphoric",
                ),
                c("Falling", 3400, "the drums race, falling strings, breathless dive", "keeps the power"),
                c(
                    "Golden sea",
                    6500,
                    "the main melody returns even bigger, triumphant and wide",
                    big,
                    "ends suddenly at full power on the last beat",
                ),
                c("End", 3000, "only a long dark echo of the last chord", no=["melody", "percussion", "drums"]),
            ]
        }
        put(
            f"music/{n}",
            call("music?output_format=mp3_44100_128", {"composition_plan": P, "model_id": "music_v2_5", "seed": 77}),
        )
        print(n, sum(x["duration_ms"] for x in P["chunks"]) / 1000, "s", flush=True)
