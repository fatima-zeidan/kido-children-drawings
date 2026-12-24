"""Quick checks for the app logic:  python tests/test_app_core.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kido_text as kt

def levels(text, lang="en"):
    return {h["level"] for h in kt.concerns(text, lang)}

assert "today" in levels("My father hits me when he is drunk")
assert "today" in levels("I want to die")
assert "today" in levels("I am alone at home and there is no food")
assert levels("My friend hit me at school") == {"soon"}
assert levels("Playing with my family on my birthday") == set()
assert levels("My bird died and I was very sad") == set()
assert "today" in levels("Babam beni dövüyor", "tr")
assert levels("Ailemle piknik yapmak beni mutlu eder", "tr") == set()
assert "death and loss" in kt.themes("My grandfather passed away", "en")
assert kt.names_emotion("I was very happy", "en") == "Happiness"
assert levels("A boy in the film was hit by a car") == set()
assert levels("The old tree near our school burned down") == set()
assert levels("People should not abuse street cats") == set()
assert levels("I am afraid of earthquakes") == set()
assert levels("Mom and dad fight a lot") == {"soon"}
assert "today" in levels("My father hit my mother yesterday")
assert "today" in levels("My uncle slapped me")
print("all checks passed")
