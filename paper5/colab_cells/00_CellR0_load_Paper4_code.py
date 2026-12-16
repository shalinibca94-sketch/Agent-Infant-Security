# Cell R0 - run first in a new Colab notebook before R1 or F1 (loads the Paper 4 simulation from GitHub)
!wget -q -O /content/p4.py https://raw.githubusercontent.com/shalinibca94-sketch/agent-infant-security/main/paper4_simulation.py
src = open('/content/p4.py').read(); src = src[:src.index('# %% Cell 7b')]; exec(src, globals())
