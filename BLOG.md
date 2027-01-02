# prosper — progress blog

**Newest first.** Every screenshot checked into this repository, and the story around the ones worth
a story. Read down from the top and stop when you reach something you have already seen.

**This file is written by hand.** It used to be generated from git history, which meant its captions
were commit subject lines — they said what the *change* was, never what the *picture* is, and there
was nowhere to put "we finally reached gameplay in this one, look." That is the whole point of a
blog, so the generator and its CI gate are gone.

[`COMPATIBILITY.md`](COMPATIBILITY.md) remains the per-title overview and
[`PROGRESS_TRACKER.md`](PROGRESS_TRACKER.md) the per-title rung table — that one *is* still generated
from the tracker issues, and still gated, because it is a projection of state rather than a story.

<!-- How to add an entry: see CLAUDE.md, the BLOG.md bullet under PR verification.
     Image-heavy, text-light. Pictures: as many as you have. Words: one sentence. -->

> An entry is evidence of what rendered **on the day it was written**. It is not a claim about the
> title's current state — for that, read the tracker. Nothing is ever removed when a title moves on,
> because the point of a blog is that it records *when* things happened.

## 2027-01-02

### Sifu reaches its opening level

It used to show one flat colour; now it is night, it rains, and we stand in front of the dojo, at two frames per second ([tracker](https://github.com/mattias800/prosper/issues/2885)).

![Sifu, in front of the dojo in the rain](assets/screenshots/sifu-opening-level-20270102.webp)

### Silent Hill 2 draws its opening cutscene

James, the car park and the lake are there now where the cutscene was black, but the fog is far too thick and hides most of it ([tracker](https://github.com/mattias800/prosper/issues/4024)).

![Silent Hill 2, James in the car park](assets/screenshots/silent-hill-2-cutscene-car-park-20270102.webp)
![Silent Hill 2, looking out over the lake](assets/screenshots/silent-hill-2-cutscene-lake-20270102.webp)
![Silent Hill 2, James in the fog](assets/screenshots/silent-hill-2-cutscene-james-20270102.webp)

### 007 First Light is at its title screen after three minutes

It used to spend most of its time with prosper translating its shaders; that now takes 25 seconds instead of 91 ([tracker](https://github.com/mattias800/prosper/issues/4021)).

![007 First Light, title screen](assets/screenshots/007-first-light-title-20270102.webp)

## 2027-01-01

### Ninja Gaiden 4 shows its first fight

The train, the tunnel and the fighters that were black this morning are all there now, though it still runs at a few frames per second ([tracker](https://github.com/mattias800/prosper/issues/3500)).

![Ninja Gaiden 4, the fight on the train](assets/screenshots/ninja-gaiden-4-fight-20270101.webp)
![Ninja Gaiden 4, an enemy close to the camera](assets/screenshots/ninja-gaiden-4-enemy-20270101.webp)
![Ninja Gaiden 4, in the tunnel](assets/screenshots/ninja-gaiden-4-tunnel-20270101.webp)

### Ninja Gaiden 4 gets to its first fight

*Ninja Gaiden 4* hung while starting; now its menus work and a new game runs into the first fight ([tracker](https://github.com/mattias800/prosper/issues/3500)).

![Ninja Gaiden 4, first fight](assets/screenshots/ninja-gaiden-4-first-fight-20270101.webp)

Only the sky and the sword's light show so far: the ground, the train and the fighters are still black.

![Ninja Gaiden 4, first-run settings](assets/screenshots/ninja-gaiden-4-first-run-settings-20270101.webp)

### Black Flag and Luna Abyss start

The fix that got *Ninja Gaiden 4* going also lets *Assassin's Creed Black Flag* reach its setup screens on Linux ([tracker](https://github.com/mattias800/prosper/issues/4131)), and *Luna Abyss* starts a new game with nothing dropped ([tracker](https://github.com/mattias800/prosper/issues/5038)).

![Assassin's Creed Black Flag, first-boot setup](assets/screenshots/black-flag-first-boot-setup-20270101.webp)

![Luna Abyss, difficulty select](assets/screenshots/luna-abyss-difficulty-20270101.webp)

![Luna Abyss, opening scene](assets/screenshots/luna-abyss-opening-20270101.webp)

## 2026-12-31

### Beast of Reincarnation has a face

The title screen of *Beast of Reincarnation* is complete: the traveller, the flower in the braid and the white beast ([tracker](https://github.com/mattias800/prosper/issues/2916)).

![Beast of Reincarnation, title screen](assets/screenshots/beast-of-reincarnation-title-20261231.webp)

Skin and leaves were solid white. The game lights them in small square tiles, and prosper drew only half of every square, so other Unreal games may gain from this too.

### Nikoderiko's islands, and no more black flashes

*Nikoderiko*'s title screen now has its whole world behind the logo, where there used to be nothing ([tracker](https://github.com/mattias800/prosper/issues/1885)).

![Nikoderiko, title screen](assets/screenshots/nikoderiko-title-world-20261231.webp)

Its mountains also flashed black for single frames, and so did hands and trees in *The Forgotten City*. Both games wipe their depth buffer at the start of a frame, and prosper missed that wipe whenever a frame began before the last one was on screen. It no longer does.

### The Forgotten City asks for your name

It opens an on-screen keyboard for that, which prosper did not have, so the story ended there. Now it can be typed with the controller, and the stranger is pleased to meet you ([tracker](https://github.com/mattias800/prosper/issues/1890)).

![The Forgotten City, after entering a name](assets/screenshots/forgotten-city-nice-to-meet-you-20261231.webp)

## 2026-12-30

### Little Nightmares II reaches its title screen

*Little Nightmares II* gets past its logos to the title screen and the dark shore behind it ([issue](https://github.com/mattias800/prosper/issues/4810)).

![Little Nightmares II, title screen](assets/screenshots/little-nightmares-2-title-20261230.webp)

### Super Meat Boy 3D's first level, with a level in it

*Super Meat Boy 3D* now draws the ground, the forest and Meat Boy himself, where there used to be only fog and a timer ([tracker](https://github.com/mattias800/prosper/issues/4791)).

![Super Meat Boy 3D, level 1](assets/screenshots/super-meat-boy-3d-level1-20261230.webp)

![Super Meat Boy 3D, level 1 half a minute later](assets/screenshots/super-meat-boy-3d-level1-later-20261230.webp)

### Gollum's title screen, in 3D

*The Lord of the Rings: Gollum* used to end in a white frame; it now reaches its title screen ([tracker](https://github.com/mattias800/prosper/issues/2900)).

![The Lord of the Rings: Gollum, title screen](assets/screenshots/gollum-title-20261230.webp)

### Darksiders II's films, no longer green or too fast

The opening films of *Darksiders II Deathinitive Edition* play in the right colours and at the right speed, up to the
title screen ([tracker](https://github.com/mattias800/prosper/issues/3497)).

![Darksiders II Deathinitive Edition, title screen](assets/screenshots/darksiders2-title-20261230.webp)

### Uncharted appears

*Uncharted: Legacy of Thieves Collection* shows its first pictures: the logos, the key art in 3D, the first-run
menus and the main menu with its two games ([tracker](https://github.com/mattias800/prosper/issues/3616)).

![Uncharted: Legacy of Thieves Collection, the main menu](assets/screenshots/uncharted-main-menu-20261230.webp)

![Uncharted: Legacy of Thieves Collection, the Naughty Dog logo](assets/screenshots/uncharted-naughty-dog-logo-20261230.webp)

![Uncharted: Legacy of Thieves Collection, the key art](assets/screenshots/uncharted-title-art-20261230.webp)

![Uncharted: Legacy of Thieves Collection, the first-run menu](assets/screenshots/uncharted-settings-menu-20261230.webp)

### Super Meat Boy 3D's world map

*Super Meat Boy 3D* used to abort two seconds in; it now goes through its menus to the map of the first world
([tracker](https://github.com/mattias800/prosper/issues/4791)).

![Super Meat Boy 3D, the save slots](assets/screenshots/super-meat-boy-3d-save-slots-20261230.webp)

![Super Meat Boy 3D, the map of World 1](assets/screenshots/super-meat-boy-3d-world-map-20261230.webp)

### Dawnwalker starts a new game

*The Blood of Dawnwalker* gets through its opening and loads the first level without losing the GPU, but does not
leave the loading screen yet
([tracker](https://github.com/mattias800/prosper/issues/4792)).

![The Blood of Dawnwalker, the opening](assets/screenshots/dawnwalker-opening-20261230.webp)

![The Blood of Dawnwalker, loading the first level](assets/screenshots/dawnwalker-loading-20261230.webp)

## 2026-12-29

### Onimusha's whole title screen, and the desk behind Requiem's menu

*Onimusha: Way of the Sword* now renders its title screen and main menu in full, and the desk behind *Resident Evil Requiem*'s
menu appears, for now only in some of its frames (trackers [1](https://github.com/mattias800/prosper/issues/4022),
[2](https://github.com/mattias800/prosper/issues/5035)).

![Onimusha: Way of the Sword, title screen](assets/screenshots/onimusha-title-full-20261229.webp)
![Onimusha: Way of the Sword, main menu](assets/screenshots/onimusha-menu-20261229.webp)
![Resident Evil Requiem, main menu with the desk behind it](assets/screenshots/requiem-menu-desk-20261229.webp)

### Three Capcom games that used to be black

*Onimusha: Way of the Sword* renders its title screen, *Resident Evil Village* its opening up to the house,
and *Resident Evil Requiem* its menu, still without the scene behind it (trackers
[1](https://github.com/mattias800/prosper/issues/4022), [2](https://github.com/mattias800/prosper/issues/5029), [3](https://github.com/mattias800/prosper/issues/5035)).

![Onimusha: Way of the Sword, title screen](assets/screenshots/onimusha-title-20261229.webp)
![Resident Evil Village, the opening: the drive](assets/screenshots/re-village-drive-20261229.webp)
![Resident Evil Village, the opening: the house behind the gate](assets/screenshots/re-village-house-20261229.webp)
![Resident Evil Requiem, choosing a game mode](assets/screenshots/re-requiem-menu-20261229.webp)

### Five new games

Five games tried for the first time, and all five play.

### Nine Sols

From the title through its hand-drawn opening to the first cave you can walk in ([tracker](https://github.com/mattias800/prosper/issues/5760)).

![Nine Sols, title screen](assets/screenshots/nine-sols-title-20261229.webp)
![Nine Sols, the opening: the cliff](assets/screenshots/nine-sols-opening-1-20261229.webp)
![Nine Sols, the opening: under the hat](assets/screenshots/nine-sols-opening-2-20261229.webp)
![Nine Sols, talking to Shuanshuan by the fire](assets/screenshots/nine-sols-campfire-20261229.webp)
![Nine Sols, the player has control](assets/screenshots/nine-sols-20261229.webp)
![Nine Sols, jumping to the first ledge](assets/screenshots/nine-sols-jump-20261229.webp)

### Planet of Lana 2

The menu, the prologue and the start of the first chapter ([tracker](https://github.com/mattias800/prosper/issues/5753)).

![Planet of Lana 2, main menu](assets/screenshots/planet-of-lana-2-title-20261229.webp)
![Planet of Lana 2, the prologue](assets/screenshots/planet-of-lana-2-prologue-20261229.webp)
![Planet of Lana 2, the first chapter](assets/screenshots/planet-of-lana-2-20261229.webp)

### Monument Valley 1, 2 and 3

The first level of all three (trackers [1](https://github.com/mattias800/prosper/issues/5751), [2](https://github.com/mattias800/prosper/issues/5752), [3](https://github.com/mattias800/prosper/issues/5758)). The third needs a setting that says the
player is signed in; without it the picture stays white.

![Monument Valley, first level](assets/screenshots/monument-valley-20261229.webp)
![Monument Valley 2, first level](assets/screenshots/monument-valley-2-20261229.webp)
![Monument Valley 3, the first level opens](assets/screenshots/monument-valley-3-opening-20261229.webp)
![Monument Valley 3, first level](assets/screenshots/monument-valley-3-20261229.webp)

## 2026-12-28

### Dragon Quest VII plays its opening movie, and its world has colors again

*Dragon Quest VII Reimagined* now shows its opening movie, where there was a black screen with music, and
the town of Pilchard Bay, where there was mostly white
([tracker](https://github.com/mattias800/prosper/issues/1874)).

![Dragon Quest VII, the opening movie: Estard as a small island](assets/screenshots/dragon-quest-vii-opening-movie-1-20261228.webp)
![Dragon Quest VII, the opening movie: a temple with torches](assets/screenshots/dragon-quest-vii-opening-movie-2-20261228.webp)
![Dragon Quest VII, the opening movie: running from slimes](assets/screenshots/dragon-quest-vii-opening-movie-3-20261228.webp)
![Dragon Quest VII, Pilchard Bay by day](assets/screenshots/dragon-quest-vii-pilchard-bay-20261228.webp)
![Dragon Quest VII, a cave by the beach](assets/screenshots/dragon-quest-vii-cave-20261228.webp)
![Dragon Quest VII, the sea at night](assets/screenshots/dragon-quest-vii-night-sea-20261228.webp)

### Earthion plays

The television is on: *Earthion* now shows its title screen, its story and the first stage, where
there used to be a black tube ([tracker](https://github.com/mattias800/prosper/issues/1880)).

![Earthion, launching from the carrier](assets/screenshots/earthion-stage1-carrier.webp)
![Earthion, stage 1](assets/screenshots/earthion-stage1.webp)
![Earthion, the cockpit before launch](assets/screenshots/earthion-cockpit.webp)
![Earthion, title screen](assets/screenshots/earthion-title.webp)

### Sonic Racing: CrossWorlds shows its whole lobby

*Sonic Racing: CrossWorlds* now draws its lobby, the driving tutorial and the start of the first Grand
Prix without exploding geometry ([tracker](https://github.com/mattias800/prosper/issues/1895)).

![Sonic Racing: CrossWorlds, the lobby](assets/screenshots/sonic-crossworlds-lobby-20261228.webp)
![Sonic Racing: CrossWorlds, drifting in the tutorial](assets/screenshots/sonic-crossworlds-drift-20261228.webp)
![Sonic Racing: CrossWorlds, the Grand Prix introduction](assets/screenshots/sonic-crossworlds-grand-prix-20261228.webp)

### Hi-Fi Rush has its title screen

The city, the logo and the blimps, in full colour
([tracker](https://github.com/mattias800/prosper/issues/2891)).

![Hi-Fi Rush, title screen](assets/screenshots/hi-fi-rush-title-20261228.webp)

### Astro Bot's letters shine again

The logo's letters fly in with their reflections; they used to be black
([tracker](https://github.com/mattias800/prosper/issues/1809)).

![Astro Bot, the letters flying in](assets/screenshots/astro-bot-letters-flying-20261228.webp)
![Astro Bot, the logo coming together](assets/screenshots/astro-bot-letters-landing-20261228.webp)

### Metaphor's subtitles stand on one line

![Metaphor: ReFantazio, a subtitle in the opening film](assets/screenshots/metaphor-subtitles-20261228.webp)

### Demon's Souls gets as far as making a character

Its opening film, menus and character creation run. The character that should stand to the right of the
list is still missing.

![Demon's Souls, character creation without the character](assets/screenshots/demons-souls-character-creation-20261228.webp)

## 2026-12-27

### Sonic Frontiers has a world

*Sonic Frontiers*' first Cyber Space stage now renders: Sonic, grass, shadows, rings and sky, where
there was a HUD over black ([tracker](https://github.com/mattias800/prosper/issues/1891)).

![Sonic Frontiers, first Cyber Space stage](assets/screenshots/sonic-frontiers-cyberspace-gameplay-20261227.webp)
![Sonic Frontiers, the same stage a few seconds later](assets/screenshots/sonic-frontiers-cyberspace-idle-20261227.webp)

### Title screens with their scenes behind them

*Dragon Quest VII*'s title has its blue sea and white clouds, and *The Pathless* shows its 3D scene
for the first time.

![Dragon Quest VII Reimagined, title screen](assets/screenshots/dragon-quest-vii-title-sky-20261227.webp)
![The Pathless, title screen](assets/screenshots/pathless-title-3d-20261227.webp)

### Kena draws its world on NVIDIA

*Kena* plays from the title screen into the cave on a Windows PC with an NVIDIA card, where the world
used to be black; it runs at about one frame per second
([tracker](https://github.com/mattias800/prosper/issues/3787)).

The first picture is from the finished build; the other three were taken an hour earlier.

![Kena, title screen on NVIDIA](assets/screenshots/kena-nvidia-title-20261227.webp)
![Kena, opening cutscene on NVIDIA](assets/screenshots/kena-nvidia-cutscene-20261227.webp)
![Kena, the first Pulse prompt on NVIDIA](assets/screenshots/kena-nvidia-pulse-prompt-20261227.webp)
![Kena, the cave on NVIDIA](assets/screenshots/kena-nvidia-cave-20261227.webp)

An hour earlier the grass had black holes in it: a number too small for the PS5 to notice turned into
infinity on NVIDIA, and the camera blur smeared it into discs.

![Kena, title screen on NVIDIA with black discs in the grass](assets/screenshots/kena-nvidia-title-dots-20261227.webp)

### NVIDIA cards draw what they used to skip

*Dragon Quest VII*'s waves and *Evergate*'s sky and clouds now show on an NVIDIA card
([Dragon Quest VII](https://github.com/mattias800/prosper/issues/1874),
[Evergate](https://github.com/mattias800/prosper/issues/1868)).

![Dragon Quest VII title screen on NVIDIA, with waves](assets/screenshots/dragon-quest-vii-title-nvidia-partial-wave-20261227.webp)
![Evergate main menu on NVIDIA](assets/screenshots/evergate-menu-nvidia-partial-wave-20261227.webp)

The PS5 shades pixels in groups of 64 and NVIDIA in groups of 32. We used to skip a shader whenever we
could not prove that this makes no difference. A PS5 also starts groups that are not full, so its
shaders have to cope with them, and now we run such a shader as if every group were half empty.

### Dragon Quest VII's title has its sky and sea on NVIDIA

*Dragon Quest VII*'s title screen shows its sky, clouds, sea and birds on a Windows PC with an NVIDIA card,
where it was a logo on black; the waves are still missing
([tracker](https://github.com/mattias800/prosper/issues/1874)).

![Dragon Quest VII title screen on NVIDIA](assets/screenshots/dragon-quest-vii-title-nvidia-20261227.webp)

## 2026-12-26

### Kena's opening cave, whole

*Kena* now plays from the title screen through the opening cutscene into the cave without a missing or
striped surface; it is still slow ([tracker](https://github.com/mattias800/prosper/issues/3787)).

![Kena, opening cutscene: her face lit by the staff](assets/screenshots/kena-cutscene-staff-20261226.webp)
![Kena, first gameplay: the cave after the Pulse](assets/screenshots/kena-cave-pulse-20261226.webp)
![Kena, the cave's lake by lantern light](assets/screenshots/kena-cave-lantern-20261226.webp)

### Kena's forest has its soft light

The shadows of *Kena*'s title screen are lit by the sky, as on a PS5
([tracker](https://github.com/mattias800/prosper/issues/3787)).

![Kena, title screen: before](assets/screenshots/kena-title-ambient-20261226.webp)
![Kena, title screen: after](assets/screenshots/kena-title-skylight-20261226.webp)

The game blurs a picture of its sky step by step and adds it up into nine numbers. We always read the
sharp picture instead of the blurred ones, in every game, so rough surfaces reflected too sharply
too. We also let a housekeeping step paint over the nine numbers, and never gave them to the game.

### The Pathless without the stripes, and Kena without the grey veil

The sand of *The Pathless* is even now, and the beach runs four times faster than this morning
([tracker](https://github.com/mattias800/prosper/issues/1883)).

![The Pathless, the shore](assets/screenshots/pathless-shore-even-20261226.webp)
![The Pathless, the surf](assets/screenshots/pathless-shore-surf-20261226.webp)
![The Pathless, a waterfall](assets/screenshots/pathless-waterfall-20261226.webp)

The stones and trunks of *Kena*'s title screen no longer shine grey; the soft light that a PS5 puts
in the shadows is still missing ([tracker](https://github.com/mattias800/prosper/issues/3787)).

![Kena, title screen: before](assets/screenshots/kena-title-ambient-before-20261226.webp)
![Kena, title screen: after](assets/screenshots/kena-title-ambient-20261226.webp)

Textures finer than eight bits per colour now reach the graphics card as the game stored them. They
used to be squeezed into eight bits, and a table with two 16-bit values per entry was read as four
wrong ones.

### The Pathless has its island, and we can walk on it

We now reach gameplay: the Hunter lands and walks along the shore. The land takes its shape from
textures with several layers, and prosper gave every one of them the first layer, so the mountains
were missing and the Hunter stood knee-deep in the sand
([tracker](https://github.com/mattias800/prosper/issues/1883)).

![The Pathless, the island from the sea: before](assets/screenshots/pathless-sea-before-20261226.webp)
![The Pathless, the island from the sea: after](assets/screenshots/pathless-sea-20261226.webp)

![The Pathless, the shore: before](assets/screenshots/pathless-shore-before-20261226.webp)
![The Pathless, the shore: after](assets/screenshots/pathless-shore-20261226.webp)

The dark stripes across the sand do not belong there yet.

### The Forgotten City without the green light

The snow, the rocks, the trees and the stranger are drawn, and the sky's light has its real colour:
its six sides used to be painted on top of each other
([tracker](https://github.com/mattias800/prosper/issues/1890)).

![The Forgotten City, the camp: before](assets/screenshots/forgotten-city-name-20261226.webp)
![The Forgotten City, the camp: after](assets/screenshots/forgotten-city-camp-20261226.webp)

Her skin is still too pink.

![The Forgotten City, the stranger](assets/screenshots/forgotten-city-stranger-20261226.webp)

### The worlds behind four black screens

Games keep their colour grading and their fog in small 3D textures, and draw all layers of one at
once. prosper put every layer into the first, or started from the wrong contents, so whole scenes came
out black. That is fixed for every game.

*Hi-Fi RUSH*, before and after ([tracker](https://github.com/mattias800/prosper/issues/2891)):

![Hi-Fi RUSH: before](assets/screenshots/hi-fi-rush-title-before-20261226.webp)
![Hi-Fi RUSH: after](assets/screenshots/hi-fi-rush-title-20261226.webp)

*Stray*, two cats looking out into the rain ([tracker](https://github.com/mattias800/prosper/issues/2883)):

![Stray](assets/screenshots/stray-cats-20261226.webp)

*Little Nightmares III*'s title scene ([tracker](https://github.com/mattias800/prosper/issues/1893)), and *Sonic Racing: CrossWorlds* in its
driving tutorial, now with the garage behind it ([tracker](https://github.com/mattias800/prosper/issues/1895)):

![Little Nightmares III](assets/screenshots/little-nightmares-3-title-scene-20261226.webp)
![Sonic Racing: CrossWorlds](assets/screenshots/sonic-crossworlds-tutorial-20261226.webp)

Earlier fixes also took *The Forgotten City* into its opening scene; the bright green is still our mistake
([tracker](https://github.com/mattias800/prosper/issues/1890)):

![The Forgotten City](assets/screenshots/forgotten-city-name-20261226.webp)

### Light and colour as the console computes them

Game art is stored in a brightness scale made for screens, and the PS5 converts it to real amounts of
light before it lights a scene, then back for the TV. prosper skipped both steps, so highlights glared
and shadows fell away. Both are done now, in every game.

*Kena*'s title screen before and after. The PS5's own is about this dark, though with more colour
([tracker](https://github.com/mattias800/prosper/issues/3787)):

![Kena: before](assets/screenshots/kena-title-before-srgb-20261226.webp)
![Kena: after](assets/screenshots/kena-title-srgb-20261226.webp)

*Syberia: Remastered*, before and after:

![Syberia: before](assets/screenshots/syberia-before-srgb-20261226.webp)
![Syberia: after](assets/screenshots/syberia-srgb-20261226.webp)

*The House of the Dead 2: Remake* and *Summer Sports Games*, whose track is pink on the console too:

![The House of the Dead 2](assets/screenshots/hotd2-srgb-20261226.webp)
![Summer Sports Games](assets/screenshots/summer-sports-srgb-20261226.webp)

## 2026-12-25

### Astro Bot's title logo flies in without flicker

*Astro Bot* plays its opening from the PlayStation Studios logo to the title at 4K; before today every other
frame of the logo lost its background. It still runs slowly, and the ship and "press any button" have not
appeared yet ([tracker](https://github.com/mattias800/prosper/issues/1809)).

![Astro Bot: the title](assets/screenshots/astro-bot-title-20261225.webp)

![Astro Bot: the letters flying in](assets/screenshots/astro-bot-letters-20261225.webp)

![Astro Bot: the logo lights up](assets/screenshots/astro-bot-logo-flash-20261225.webp)

![Astro Bot: the PlayStation symbols](assets/screenshots/astro-bot-symbols-20261225.webp)

![Astro Bot: the opening sequence](assets/screenshots/astro-bot-opening-20261225.webp)

## 2026-12-24

### Syberia's hotel lobby is lit, and its menu shows the whole scene

*Syberia: Remastered* now draws its first playable room with all its lamps, and the train compartment behind its
menu; the menu may still be too bright, and it runs at about 4 frames per second
([tracker](https://github.com/mattias800/prosper/issues/1619)).

![Syberia: Remastered: the hotel lobby](assets/screenshots/syberia-hotel-lobby-20261224.webp)

![Syberia: Remastered: the main menu](assets/screenshots/syberia-main-menu-20261224.webp)

## 2026-12-23

### Windows games run faster because the graphics card wakes up

prosper hands the GPU many short jobs, so the NVIDIA driver took an RTX 4090 for nearly idle and left it at a
fraction of its clock speed. `prosper-app` now asks for full speed: *Blasphemous 2* went from about 21 to 26 fps
and *Dragon Quest VII* from about 9 to 10 in the final test, for 20 to 35 W more power
([#5642](https://github.com/mattias800/prosper/issues/5642)). A second fix gave *Dragon Quest VII* about 13% more:
Windows no longer takes an exception each time a game thread looks up its own data
([#5643](https://github.com/mattias800/prosper/issues/5643)).

### Dragon Quest VII's title gets its blue glow back on NVIDIA

The *Dragon Quest VII Reimagined* title screen has its blue background glow again on an RTX 4090; the sky and
sea behind the logo are still missing ([#5604](https://github.com/mattias800/prosper/issues/5604)).

![Dragon Quest VII Reimagined: the title screen](assets/screenshots/dragon-quest-vii-title-nvidia-i5604.webp)

### The Dead Cells hero gets a body back on NVIDIA

The *Dead Cells* hero is drawn in full on an RTX 4090, and the stone edge of the floor is back too
([#5600](https://github.com/mattias800/prosper/issues/5600)).

![Dead Cells: the hero in the Prisoners' Quarters](assets/screenshots/PPSA15552-dead-cells/2026-12-23-hero-body-nvidia-i5600.webp)

## 2026-12-22

### Dead Cells gets past its loading screen on Windows

*Dead Cells* now finishes loading and reaches the Prisoners' Quarters on a Windows PC with an RTX 4090. The hero's
body is still missing here; only the flame head and the scarf are drawn
([#5600](https://github.com/mattias800/prosper/issues/5600)).

![Dead Cells: the Prisoners' Quarters](assets/screenshots/PPSA15552-dead-cells/2026-12-22-prisoners-quarters-nvidia-i5596.webp)

### Evergate's hero gets their hair back on NVIDIA

The hero's flame hair is drawn again in the first level; before, they were a bald white ball ([#5580](https://github.com/mattias800/prosper/issues/5580)).

<p align="center"><img src="assets/screenshots/PPSA01885-evergate/2026-12-22-hero-hair-nvidia-after-i5580.webp" alt="After: Evergate's hero with white flame hair on a snowy ledge between glowing plants; Windows prosper-app, RTX 4090, scripted route, 120 s"></p>
<p align="center"><img src="assets/screenshots/PPSA01885-evergate/2026-12-22-tutorial-jump-nvidia-i5580.webp" alt="After: the hero in mid-jump above the first ledge, with a pink glow on the ground below; Windows prosper-app, RTX 4090, same route, 136 s"></p>

The first scene before the fix:

<p align="center"><img src="assets/screenshots/PPSA01885-evergate/2026-12-22-hero-hair-nvidia-before-i5580.webp" alt="Before: the same ledge, the hero has a smooth round head without hair; Windows prosper-app, RTX 4090, same route, 120 s"></p>

### Evergate's portals light up on NVIDIA

Each gate on the save-slot screen now shows the glowing portal inside it; before, the gates were empty ([#5580](https://github.com/mattias800/prosper/issues/5580)).

<p align="center"><img src="assets/screenshots/PPSA01885-evergate/2026-12-22-save-slots-portals-nvidia-after-i5580.webp" alt="After: the Evergate save-slot screen with a glowing red portal inside each of the two gates; Windows prosper-app, RTX 4090, scripted route, 24 s"></p>

The same screen before:

<p align="center"><img src="assets/screenshots/PPSA01885-evergate/2026-12-22-save-slots-portals-nvidia-before-i5580.webp" alt="Before: the same screen with two empty gates; Windows prosper-app, RTX 4090, scripted route"></p>

### Evergate gets its sky back on NVIDIA

On NVIDIA cards, the sky, clouds and ruins behind Evergate's save slots were a flat dark blue; now they are drawn, and the game plays on Windows from the menu into the first tutorial. The gates themselves are still empty: the portal inside each one uses a shader prosper still refuses ([#5577](https://github.com/mattias800/prosper/issues/5577)).

<p align="center"><img src="assets/screenshots/PPSA01885-evergate/2026-12-22-save-slots-nvidia-before-i5577.webp" alt="Before, main 1b62ee099: the Evergate save-slot screen with two gates on a flat dark blue background; Windows prosper-app, RTX 4090, route reach-first-gameplay-realtime.pad, 90 s"></p>
<p align="center"><img src="assets/screenshots/PPSA01885-evergate/2026-12-22-save-slots-nvidia-after-i5577.webp" alt="After: the same screen with a starry sky, clouds and dark ruins behind the two gates; Windows prosper-app, RTX 4090, same route, 90 s"></p>
<p align="center"><img src="assets/screenshots/PPSA01885-evergate/2026-12-22-tutorial-windows-nvidia-i5577.webp" alt="Evergate's tutorial room with the player in the air and the Hold to jump higher prompt; Windows prosper-app, RTX 4090, the same route with later Cross presses added, 140 s"></p>

### GTA V's bank comes into focus

The second robber, the signs and everything else at that distance were smeared; now they are sharp ([#5584](https://github.com/mattias800/prosper/pull/5584)).

<p align="center"><img src="assets/screenshots/gta5-bank-focus-after.webp" alt="After: the GTA V bank lobby with readable small print on the signs and a sharp second robber in the doorway; Linux prosper-app, route reach-performance-story.pad, 330 s"></p>

The same spot before:

<p align="center"><img src="assets/screenshots/gta5-bank-focus-before.webp" alt="Before: the same lobby with blurred signs, counter and second robber; Linux prosper-app, route reach-performance-story.pad, 330 s"></p>

### GTA V's bank gets its light back

The ceiling, the left wall and the room behind the door were black; now light reaches them ([#4713](https://github.com/mattias800/prosper/issues/4713)).

<p align="center"><img src="assets/screenshots/gta5-bank-light-after.webp" alt="After: the GTA V bank lobby with a visible panelled ceiling, a grey left wall and a lit back room behind the second robber; Linux prosper-app, route reach-performance-story.pad, 330 s"></p>

The same spot before:

<p align="center"><img src="assets/screenshots/gta5-bank-light-before.webp" alt="Before, main d3b249eb8: the same lobby with a black ceiling, a mostly black left wall and a black floor in the back room; Linux prosper-app, route reach-performance-story.pad, 330 s"></p>

### GTA V's bank gets its surfaces back

The signs, the counter, the wood panels and the floor of GTA V's bank were solid black; now they are drawn ([#5518](https://github.com/mattias800/prosper/issues/5518)).

<p align="center"><img src="assets/screenshots/gta5-bank-surfaces-after.webp" alt="After: the GTA V bank lobby with readable Security notice and Warning signs, a lit wooden counter, radiator and blue-grey floor; Linux prosper-app, route reach-performance-story.pad, 330 s"></p>

The same spot before:

<p align="center"><img src="assets/screenshots/gta5-characters-after.webp" alt="Before: the same lobby with black rectangles where the signs are and a black counter and floor; Linux prosper-app, route reach-performance-story.pad, pad flip 4325"></p>

### GTA V's people are back

Everyone in GTA V's bank heist had gone invisible, leaving their guns floating in the air; now they are drawn again ([#5561](https://github.com/mattias800/prosper/issues/5561)).

<p align="center"><img src="assets/screenshots/gta5-characters-missing-before.webp" alt="Before, main b19523357: the GTA V bank lobby with two rifles floating where the player and the second robber stand; Linux prosper-app, route reach-performance-story.pad, pad flip 4500"></p>
<p align="center"><img src="assets/screenshots/gta5-characters-after.webp" alt="After: the same lobby with the masked player in a red plaid shirt and backpack, the second robber in the doorway, and the prompt Go to the guard; Linux prosper-app, route reach-performance-story.pad, pad flip 4325"></p>

### Evergate's lightning strikes

The thunderstorm behind Evergate's intro and tutorial room now has its lightning; the shader that draws it was refused until now ([#5558](https://github.com/mattias800/prosper/issues/5558)).

<p align="center"><img src="assets/screenshots/evergate-lightning-intro.webp" alt="Evergate intro: white lightning branches across a dark red sky above glowing bulb flowers; Linux prosper-app, route reach-first-gameplay-realtime.pad, pad flip 2700"></p>
<p align="center"><img src="assets/screenshots/evergate-lightning-tutorial.webp" alt="Evergate tutorial room: a large lightning strike over the platform with the Hold to jump higher prompt; Linux prosper-app, route reach-first-gameplay-realtime.pad, pad flip 5700"></p>

## 2026-10-26

### Tomb Raider I's Croft Manor renders

Tomb Raider I's Lara's Home, a field of huge orange triangles on every build until now, renders: two shapes of 32-bit index buffer were being read as 16-bit ([#4637](https://github.com/mattias800/prosper/issues/4637)).

<p align="center"><img src="assets/screenshots/tomb-raider-1-laras-home.webp" alt="Tomb Raider I, Lara's Home: Lara from behind in a wood-panelled room facing a window seat with cushions under two arched windows, patterned carpet, a red chair and a framed painting; Linux prosper-app, route reach-gameplay.pad, flip 4800"></p>

## 2026-10-15

### Kena's title world holds on every frame, on a default build

The default build now renders *Kena*'s sunlit title world on every frame, with no noise frames, because the compute program behind the flicker compiles ([#5183](https://github.com/mattias800/prosper/issues/5183), [#5175](https://github.com/mattias800/prosper/issues/5175)).

<p align="center"><img src="assets/screenshots/issue-5183-kena-title-default-odd-frame.webp" alt="Kena: Bridge of Spirits title menu over the sunlit forest shrine with light shafts; Linux RADV prosper-app, default build, PROSPER_NULL_PAGE=1 and -force-gfx-direct, pad flip 241 (an odd present, which was noise before)"></p>
<p align="center"><img src="assets/screenshots/issue-5183-kena-title-main-vs-candidate.webp" alt="Four consecutive presents, flips 240 to 243. Top row, main c3c1b4699: world and full-screen noise alternate. Bottom row, this change: the lit world on all four"></p>

### Kena's title world renders on a default build, every other frame

With the fresh-mask guard on, *Kena*'s title menu now draws over its forest-shrine world; the odd frames stay noise until the flicker fix ([#5175](https://github.com/mattias800/prosper/issues/5175)) can reach its compute program, which a separate dispatcher refusal still blocks ([#5181](https://github.com/mattias800/prosper/issues/5181)).

<p align="center"><img src="assets/screenshots/issue-5174-kena-title-world.webp" alt="Kena: Bridge of Spirits title menu over the forest shrine world; Linux RADV prosper-app, default guard, PROSPER_NULL_PAGE=1 and -force-gfx-direct, pad flip 240"></p>
<p align="center"><img src="assets/screenshots/issue-5174-kena-title-flicker-sheet.webp" alt="Contact sheet of 97 frames from flips 220 to 420 of the same run: 48 show the world, 49 show full-screen block noise under the menu"></p>

### Kena's title world no longer flickers to noise on every other frame

One skipped compute dispatch caused the flicker. The world now holds on every frame, and the sun shafts and haze are back with it. These captures use a local build with the separate fresh-mask guard switched off, because the default build is still black ([#5175](https://github.com/mattias800/prosper/issues/5175)).

<p align="center"><img src="assets/screenshots/issue-5175-kena-title-after.webp" alt="Kena: Bridge of Spirits title menu over the sunlit forest shrine with light shafts; Linux RADV prosper-app, local build with the fresh-mask guard off, pad flip 231"></p>
<p align="center"><img src="assets/screenshots/issue-5175-kena-title-after-consecutive.webp" alt="Eight consecutive frames, pad flips 230 to 237, all showing the same lit world under the menu"></p>
<p align="center"><img src="assets/screenshots/issue-5175-kena-title-before-burst.webp" alt="Before: eight consecutive presents from the same local main build, flips 177 to 184, alternating full-screen noise and the world"></p>

## 2026-10-14

### Kena's title world is back underneath its remaining black-screen cause

With #4949's fresh-mask guard switched off in a local build, current `main` draws *Kena*'s title-menu world again, on every even frame, with noise on every odd frame. The default build is still black, so this shows what the remaining fix (#5026) should uncover; it is not a default-route result ([#5168](https://github.com/mattias800/prosper/issues/5168)).

<p align="center"><img src="assets/screenshots/issue-5168-kena-title-guard-off-world.webp" alt="Kena: Bridge of Spirits title menu over the forest shrine world; Linux RADV prosper-app, main bd607818e with a local switch disabling the fresh-mask guard, pad flip 298 (even present)"></p>
<p align="center"><img src="assets/screenshots/issue-5168-kena-title-guard-off-flicker.webp" alt="Contact sheet of 29 frames from flips 220 to 420 of the same run: 18 even presents show the world, 11 odd presents show full-screen block noise under the menu"></p>

### A new alarm catches a picture that flickers

prosper now raises a `frame-flicker` alarm when the presented picture alternates from frame to frame, and saves a burst of consecutive frames as evidence. Here it caught *Kena*'s title screen at commit `e0b0e24c`: the world on even guest flips and noise on odd ones, so any single screenshot of that build was good or broken by chance ([#5152](https://github.com/mattias800/prosper/issues/5152)).

<p align="center"><img src="assets/screenshots/kena-flicker-burst-flip168-world.webp" alt="Kena: Bridge of Spirits title menu over the 3D forest, guest flip 168; Linux RADV prosper-app, PROSPER_NULL_PAGE=1 and -force-gfx-direct, build e0b0e24c plus the flicker branch, frame-flicker auto burst frame 1 of 8"></p>
<p align="center"><img src="assets/screenshots/kena-flicker-burst-flip169-noise.webp" alt="The very next frame, guest flip 169: the 3D layer is coloured noise under the menu; same run and burst, frame 2 of 8"></p>

## 2026-10-12

### Two Metal Gear Solid collection titles reach their first screens

*Metal Gear Solid: Peace Walker* now renders its content warning, matchmaking notice and language-selection menu at 4K, and *MGS4* its content-warning card, before both go black ([Peace Walker tracker #5033](https://github.com/mattias800/prosper/issues/5033), [MGS4 tracker #5032](https://github.com/mattias800/prosper/issues/5032), [black screen #5025](https://github.com/mattias800/prosper/issues/5025)).

<p align="center"><img src="assets/screenshots/mgs-peace-walker-language-select.webp" alt="Metal Gear Solid: Peace Walker language selection with the cover art and the 1974 Peace Walker Incident panel; Linux RADV prosper-app, default launch, pad flip 1800"></p>

Five more new titles were measured the same day without a verified game image: *Resident Evil Village*, *Resident Evil 4*, *MGS Δ: Snake Eater* and *STAR WARS: Galactic Racer* presented no picture, and *RESIDENT EVIL requiem* presented about 40 frames whose contents were not captured (trackers #5029 to #5035).

## 2026-10-10

### Metaphor reaches its name prompt, with hard-to-read text

*Metaphor: ReFantazio* reaches the protagonist-name prompt, where the owner noticed the letters align to the top instead of the bottom; this run does not establish a fix for its movies ([tracker #2876](https://github.com/mattias800/prosper/issues/2876), [movie issue #3801](https://github.com/mattias800/prosper/issues/3801)).

<p align="center"><img src="assets/screenshots/issue-4852-metaphor-name-prompt.webp" alt="Metaphor protagonist-name prompt, Who are you who shall guide the protagonist?, with hard-to-read letter alignment; Linux RADV prosper-app, immediate present, existing SYSTEM save copy, scripts/metaphor/reach-title-screen.pad, scheduled host frame 2500; no movie checkpoint claimed"></p>
<p align="center"><img src="assets/screenshots/issue-4852-metaphor-name-prompt-f9.webp" alt="The same Metaphor name prompt held later in the visible run, with the owner-reported text alignment defect; owner F9 screenshot, producer_submit_captured sidecar and serialized three-submit bundle; replay pixel match unverified"></p>

### Crisis Core's movies and menu backgrounds lose their stripes

*Crisis Core –Final Fantasy VII– Reunion* now plays correct movies and menu backgrounds, which the owner checked by eye; the later 3D scene remains nearly black ([#4852](https://github.com/mattias800/prosper/issues/4852), [tracker #1894](https://github.com/mattias800/prosper/issues/1894), [3D follow-up #4858](https://github.com/mattias800/prosper/issues/4858)).

<p align="center"><img src="assets/screenshots/issue-4852-crisis-movie-fixed.webp" alt="Crisis Core movie after the fix: a correctly arranged Shinra Electric Power Company industrial sign; Linux RADV prosper-app, immediate present, Cross at 60 seconds then owner-operated route, scheduled frame 1500; full renderer cadence"></p>
<p align="center"><img src="assets/screenshots/issue-4852-crisis-movie-before.webp" alt="Crisis Core movie before the fix: horizontal stripes across the scene and a solid green lower band; Linux RADV prosper-app baseline fca8179ba8b1, immediate present, same route, owner F9 screenshot"></p>
<p align="center"><img src="assets/screenshots/issue-4852-crisis-menu-before.webp" alt="Crisis Core main menu before the fix: readable NEW GAME and LOAD GAME UI over striped movie pixels and a magenta lower band; same baseline run, scheduled frame 1500"></p>
<p align="center"><img src="assets/screenshots/issue-4852-crisis-language-before.webp" alt="Crisis Core voice-language menu before the fix: readable settings over a horizontally striped movie background; same baseline run, owner F9 screenshot"></p>
<p align="center"><img src="assets/screenshots/issue-4852-crisis-3d-still-dark.webp" alt="Crisis Core first 3D scene after the movie fix: nearly black geometry with green highlights; same fixed visible run, owner F9 screenshot; its replay bundle failed the 1 GiB RTT seed limit"></p>

## 2026-10-09

### Yakuza Kiwami shows its first picture

*Yakuza Kiwami* now draws the Ryu Ga Gotoku Studio logo; until today every one of its draws was dropped and nothing reached the window ([tracker #2864](https://github.com/mattias800/prosper/issues/2864)).

<p align="center"><img src="assets/screenshots/yakuza-kiwami-rgg-studio-logo.webp" alt="Yakuza Kiwami boot logo: the Ryu Ga Gotoku Studio dragon kanji in a black brush square on white; Linux prosper-app, default launch, snapshot at guest flip 600"></p>

### The Blood of Dawnwalker reaches its title screen on its first run

On its first run in prosper, *The Blood of Dawnwalker* plays its intro and stops on a lit 3D title menu, which the owner checked by eye and found correct ([tracker #4792](https://github.com/mattias800/prosper/issues/4792)).

<p align="center"><img src="assets/screenshots/blood-of-dawnwalker-title-screen.webp" alt="The Blood of Dawnwalker title menu: the hero on a spire above a night-time town and castle, with New Game, Settings, Extras and Credits on the left; Linux prosper-app, owner-played route, F9 frame grab"></p>
<p align="center"><img src="assets/screenshots/blood-of-dawnwalker-intro-cinematic.webp" alt="The Blood of Dawnwalker intro cinematic: a hooded rider on horseback at dusk; Linux prosper-app, route reach-title-screen.pad, snapshot at pad flip 1200"></p>
<p align="center"><img src="assets/screenshots/blood-of-dawnwalker-title-card.webp" alt="The Blood of Dawnwalker title card on red, Press X to continue; Linux prosper-app, route reach-title-screen.pad, snapshot at pad flip 2000"></p>

### PGA TOUR 2K25 reaches its title screen

*PGA TOUR 2K25* used to die before its first frame. A plain launch now reaches its 4K title screen at about 60 fps; the studio logo before it draws upside down ([tracker #2895](https://github.com/mattias800/prosper/issues/2895)).

<p align="center"><img src="assets/screenshots/pga-tour-2k25-title-screen.webp" alt="PGA TOUR 2K25 title screen: key art of three golfers under the 2K25 logo, with a CONTINUE prompt; Linux prosper-app, default launch, snapshot at pad flip 12000"></p>
<p align="center"><img src="assets/screenshots/pga-tour-2k25-studio-logo-flipped.webp" alt="The HB Studios logo drawn upside down on black; Linux prosper-app, default launch, snapshot at pad flip 1200"></p>

### Beast of Reincarnation reaches its title screen

*Beast of Reincarnation* now gets past its boot dialogs to the New Game / Settings title screen without a diagnostic switch, at about 4 fps ([tracker #2916](https://github.com/mattias800/prosper/issues/2916)).

<p align="center"><img src="assets/screenshots/beast-of-reincarnation-title-screen.webp" alt="Beast of Reincarnation title screen: the logo with New Game and Settings beneath it on black; Linux prosper-app, route advance-boot-dialogs.pad, snapshot at pad flip 600"></p>

### ArcRunner plays its intro on a plain launch

*ArcRunner* used to crash within seconds of a plain launch. Now it plays its 4K intro cinematic, then holds on a black screen before the title ([tracker #1817](https://github.com/mattias800/prosper/issues/1817)).

<p align="center"><img src="assets/screenshots/arcrunner-intro-cinematic-default-launch.webp" alt="ArcRunner intro cinematic: two armoured figures in a neon-lit rainy street at night; Linux prosper-app, default launch, snapshot at pad flip 300"></p>

### Afterdream gets past its language menu into its opening scene

*Afterdream* runs at a steady 60 fps on its first run: the first-boot language menu, then a pixel-art dialogue scene in a sitting room. No title screen has shown up yet ([tracker #4793](https://github.com/mattias800/prosper/issues/4793)).

<p align="center"><img src="assets/screenshots/afterdream-opening-scene.webp" alt="Afterdream opening scene: two characters seated in a dim sitting room with red curtains and a grandfather clock, subtitle Would it help if you closed your eyes?; Linux prosper-app, route reach-opening-scene.pad, snapshot at pad flip 12000"></p>
<p align="center"><img src="assets/screenshots/afterdream-language-menu.webp" alt="Afterdream first-boot language menu listing English, Chinese, German, Korean and Japanese on a dark curved screen; Linux prosper-app, default launch, snapshot at pad flip 600"></p>

## 2026-10-08

### Kena's dark cave is too bright, but not because of exposure

Kena's exposure is a constant the game computes, and prosper reproduces it correctly. prosper's cave is nine times too bright because sky and ambient light reach the walls unoccluded; on PS5, distance-field occlusion blocks them ([#4766](https://github.com/mattias800/prosper/issues/4766)).

### Kena: Bridge of Spirits gets its depth of field

The grass and stones nearest the camera in Kena's title-menu forest now blur, as they do on PS5; the frame is still brighter than the console's and the white flowers are still missing ([tracker #3787](https://github.com/mattias800/prosper/issues/3787)).

<p align="center"><img src="assets/screenshots/kena-title-menu-dof.webp" alt="Kena: Bridge of Spirits title menu over the forest shrine, with the foreground grass and the stone cat statues on the right softly out of focus; Linux prosper-app, route linux-reach-level-load.pad, snapshot at pad flip 420"></p>

The path below the shrine: `main` (top), with the fix (middle), and the PS5 oracle (bottom).

<p align="center"><img src="prosper/docs/screenshots/kena-title-dof-main-fix-oracle.webp" alt="Three crops of the foreground below Kena's shrine: on main every leaf is sharp; with the fix the nearest foliage and stones are blurred; the PS5 oracle shows the same blur with white flowers"></p>

### Kena: Bridge of Spirits gets past its first level load and into gameplay

On Linux, Kena now gets through the first level load: the opening cutscene plays, and the world draws behind the first gameplay prompt. It is dim and blue, and Kena's hair is black ([tracker #3787](https://github.com/mattias800/prosper/issues/3787)).

<p align="center"><img src="assets/screenshots/kena-opening-cutscene.webp" alt="Kena: Bridge of Spirits opening cutscene, letterboxed: Kena's staff glows blue beside a green lens flare among forest roots; Linux prosper-app, route linux-reach-level-load.pad, snapshot at pad flip 1450"></p>
<p align="center"><img src="assets/screenshots/kena-first-gameplay-prompt-world.webp" alt="Kena: Bridge of Spirits first gameplay prompt 'Press … to Pulse' over the rendered cave, with Kena from behind, tree roots, ferns and a stone path; her hair is black and the scene is dim and blue; Linux prosper-app, route linux-reach-level-load.pad, snapshot at pad flip 1600"></p>

### Kena: Bridge of Spirits gets its ferns, its canopy and its light shafts

Kena's title-menu forest now has its ferns, grass, tree canopy and sun shafts, and the grey haze is reduced, with the fog adding about half the light it did; it is still brighter and paler than on PS5, and the white flowers are missing ([tracker #3787](https://github.com/mattias800/prosper/issues/3787)).

<p align="center"><img src="assets/screenshots/kena-title-menu-foliage.webp" alt="Kena: Bridge of Spirits title menu over the forest shrine, now with ferns and grass in the foreground, a leafy canopy overhead and sun shafts through the trees; Linux prosper-app, route linux-reach-level-load.pad, snapshot at pad flip 420"></p>

`main` (top left), with shadows reaching the fog (top right), with the foliage fix as well (bottom left), and the PS5 oracle (bottom right).

<p align="center"><img src="prosper/docs/screenshots/kena-title-grade-main-fixes-oracle.webp" alt="Four Kena title-menu frames: main is washed out by uniform grey haze; with the shadow fix the haze is reduced; with the foliage fix ferns, grass and canopy appear; the PS5 oracle is darker and more saturated with white flowers"></p>

## 2026-10-07

### Kena: Bridge of Spirits gets its sun back

Sunlight and leaf shadows fall on the path in front of Kena's title-menu shrine; the grade is still far too bright and the ferns and flowers are still missing ([#4703](https://github.com/mattias800/prosper/issues/4703), [tracker #3787](https://github.com/mattias800/prosper/issues/3787)).

<p align="center"><img src="assets/screenshots/kena-title-menu-sunlit.webp" alt="Kena: Bridge of Spirits title menu over the forest shrine, with a sunlit patch of grass and leaf shadows on the path in the foreground; Linux prosper-app, route linux-reach-level-load.pad, F9 frame at 222 s"></p>

Left to right: `main`, this fix, and the PS5 oracle, cropped to the path below the shrine.

<p align="center"><img src="prosper/docs/screenshots/issue-4703-kena-sun-main-fix-oracle.webp" alt="Three crops of the path below Kena's shrine: on main the ground is black; with the fix a sunlit grass patch and shadows appear; the PS5 oracle shows dense ferns, flowers and a darker grade"></p>

### Kena: Bridge of Spirits draws its title-menu world

The shrine and forest now draw behind Kena's title menu on Linux. The foreground grass and the light shafts are still missing ([tracker #3787](https://github.com/mattias800/prosper/issues/3787), [#3835](https://github.com/mattias800/prosper/issues/3835)).

<p align="center"><img src="assets/screenshots/kena-title-menu-world.webp" alt="Kena: Bridge of Spirits title menu, New Game / Load Game / Options and Version 1.16, over the forest shrine with its blue deer mask, lanterns and stone cairns; Linux prosper-app, default launch, F9 frame at 235 s"></p>

## 2026-10-06

### Assassin's Creed Black Flag Resynced no longer opens on solid red

The red wash in the first two seconds and on screen transitions was a render target's old contents being read through a view that needs twice the bytes the target holds (probably reused memory); those frames are now black ([#4197](https://github.com/mattias800/prosper/issues/4197)). No picture: the fixed frames are plain black, which is the honest reading until the title's startup draws render.

### Tomb Raider: one manor renders and the other explodes

Tomb Raider II's Croft Manor renders textured on current `main`, while Tomb Raider I's is a handful of huge triangles on every build back to v0.2.2: the repo's timed route had quietly started arriving in the other game ([#4637](https://github.com/mattias800/prosper/issues/4637), [tracker #2990](https://github.com/mattias800/prosper/issues/2990)).

<p align="center"><img src="assets/screenshots/tomb-raider-2-laras-home-steps.webp" alt="Tomb Raider II, Lara's Home: Lara from behind facing timber steps between brick walls, hedges on the right, Winston with his tray at the left edge; Linux prosper-app, route reach-tr2-laras-home.pad, flip 5000"></p>
<p align="center"><img src="assets/screenshots/tomb-raider-1-laras-home-exploded.webp" alt="Tomb Raider I, Lara's Home: the screen filled by a few huge orange triangles radiating from a point; Linux prosper-app, route reach-gameplay.pad, flip 4800"></p>

### Assassin's Creed Black Flag Resynced shows its health warning on a black background

The title's epilepsy-warning screen now draws white text on black, where it first drew on saturated red and then on black with green stripes ([tracker #4131](https://github.com/mattias800/prosper/issues/4131)). Windows `prosper-app`, default launch, about 32 seconds in: red (before), green stripes (after the fast-clear fix), black (after the linear-pitch fix).

<p align="center"><img src="assets/screenshots/ac-black-flag-warning-red.webp" alt="Black Flag warning screen with the text over a saturated red background; Windows prosper-app, default launch"></p>
<p align="center"><img src="assets/screenshots/ac-black-flag-warning-green-lines.webp" alt="Black Flag warning screen on black with green horizontal lines; same run after the fast-clear fix"></p>
<p align="center"><img src="assets/screenshots/ac-black-flag-warning-fixed.webp" alt="Black Flag warning screen, white text on a clean black background; same run after the linear-pitch fix"></p>

### Dragon Quest VII's title gets its clouds and sea back

The title screen's sky now has clouds and the sea has waves and sun glints, where it used to be two flat gradients ([tracker #1874](https://github.com/mattias800/prosper/issues/1874)). Before, then after:

<p align="center"><img src="assets/screenshots/dq7-title-sky-sea-before-predication.webp" alt="Dragon Quest VII Reimagined title screen before the fix: logo over a flat blue sky gradient and a smooth flat blue sea; Linux prosper-app F9 grab, RADV, Cross pulses at 3-18 s, about 42 s"></p>
<p align="center"><img src="assets/screenshots/dq7-title-sky-sea-after-predication.webp" alt="Dragon Quest VII Reimagined title screen after the fix: clouds in the sky and a textured sea with bright sun glints; Linux prosper-app F9 grab, RADV, Cross pulses at 3-18 s, about 75 s"></p>

The clouds are still fainter than on a PS5.

### MOUSE: P.I. For Hire: the room is there

*MOUSE: P.I. For Hire* now renders its first gameplay scene: a pair of doors, and behind them the room, its furniture and lamps, under the HUD that used to sit over black.

<p align="center"><img src="assets/screenshots/mouse-pi-gameplay-doors.webp" alt="MOUSE: P.I. For Hire as its first gameplay scene opens: closed double doors with a round emblem at their centre, the objective, compass and health badge drawn over them, and the subtitle Jack Pepper: Now... Where did that bastard go?; Linux prosper-app, RADV, scripts/mouse-pi-PPSA26578/reach-gameplay.pad, flip 1600"></p>

<p align="center"><img src="assets/screenshots/mouse-pi-gameplay-room.webp" alt="MOUSE: P.I. For Hire in first-person gameplay, the doors now open: a dim wood-panelled room with a STAFF ONLY door, a counter, double doors, two wall lamps and a table under a white cloth, and the objective, compass and health badge drawn over it; Linux prosper-app, RADV, the same route, flip 2000"></p>

It is a dark scene, and whether it is as dark as it should be has not been checked against a PS5. The cause of the black world, and the two things it was not, are in the [status page](prosper/docs/games/MOUSE_PI_STATUS.md); the [tracker](https://github.com/mattias800/prosper/issues/4556) has the rest.

### MOUSE: P.I. For Hire: a scripted route into gameplay, and a dark world that is not what the log said

*MOUSE: P.I. For Hire* can now be driven from boot into its first gameplay scene by a script, and nothing in that scene is refused, dropped or skipped any more. The scene is still dark.

<p align="center"><img src="assets/screenshots/mouse-pi-difficulty-select.webp" alt="MOUSE: P.I. For Hire difficulty select: three framed cartoon portraits labelled Rookie, Detective and Supersleuth on a patterned wall, with a Confirm prompt; Linux prosper-app, RADV, scripts/mouse-pi-PPSA26578/reach-gameplay.pad, flip 1300"></p>

<p align="center"><img src="assets/screenshots/mouse-pi-intro-cinematic.webp" alt="MOUSE: P.I. For Hire intro: an airship over a city skyline inside a soft vignette; Linux prosper-app, RADV, the same route, flip 1600. This is the game's intro sequence playing, which may be a movie rather than a rendered scene"></p>

<p align="center"><img src="assets/screenshots/mouse-pi-gameplay-still-dark.webp" alt="MOUSE: P.I. For Hire first gameplay scene: objective text, compass and health badge over a scene that is black except for two lamps and a lit patch of floor; Linux prosper-app, RADV, the same route, flip 2000, with the GDS read of PR 4615"></p>

Two fixes went in on the way ([#4609](https://github.com/mattias800/prosper/pull/4609), [#4615](https://github.com/mattias800/prosper/pull/4615)) and gave back every draw and compute dispatch the log said was lost; the last picture is with both in place and is the same picture as before, so the [tracker](https://github.com/mattias800/prosper/issues/4556) has what is ruled out and what comes next.

### Two titles stop losing their picture to a clean-up pass

*Beast of Reincarnation* now shows its Digital Deluxe bonus dialog on a default launch, and *Dragon Quest VII Reimagined*'s adventure-log menu holds steady instead of flashing white and blue ([#4568](https://github.com/mattias800/prosper/pull/4568)).

Both titles ask the GPU for an "eliminate fast clear" pass: a metadata clean-up that writes no colour on real hardware. prosper keeps its render targets uncompressed, so there is nothing to clean up, but it was running the pass as an ordinary draw. That painted whatever pixel shader happened to be bound over the whole frame. The pass is now recognised by the small rectangle program the system library draws it with, so the same mode setting left latched on an ordinary draw still renders.

<p align="center"><img src="assets/screenshots/beast-reincarnation-deluxe-dialog.webp" alt="Beast of Reincarnation: Digital Deluxe Version bonus received dialog listing Big Dipper, Black Shiba Skin, Special Hat, Amber and crop seedlings, with an OK button; Linux tools/screenshot, RADV, default launch, no input, about 20 s"></p>
<p align="center"><img src="assets/screenshots/dq7-adventure-log-menu-efc.webp" alt="Dragon Quest VII Reimagined adventure-log menu with three unused slots over the dimmed title background; Linux tools/screenshot, RADV, scripts/dragon-quest-vii/reach-title-screen.pad, about 40 s"></p>

### Kena's refused shaders: 56 programs down to about 10

No new picture yet; Kena's world is still black behind the title menu. But the number of shader programs prosper refuses to translate there fell from 56 to about 10 over four fixes, and the dropped vertex draws fell from about 4,300 to about 800 every five seconds ([#4576](https://github.com/mattias800/prosper/pull/4576), [#4584](https://github.com/mattias800/prosper/pull/4584), [#4587](https://github.com/mattias800/prosper/pull/4587), [#4588](https://github.com/mattias800/prosper/pull/4588); [tracker #3787](https://github.com/mattias800/prosper/issues/3787)).

### Rayman 30th Anniversary Edition plays its first level on the first try

A title nobody had launched before boots to its game carousel and plays the first level of the original Rayman at a steady 60 frames per second ([tracker #4552](https://github.com/mattias800/prosper/issues/4552)). These frames come from an unscripted run driven from a controller.

<p align="center"><img src="assets/screenshots/rayman30-health-warning.webp" alt="Rayman 30th Anniversary Edition health warning screen; Linux prosper-app, RADV, unscripted run driven from a controller, flip 300"></p>
<p align="center"><img src="assets/screenshots/rayman30-game-carousel.webp" alt="Rayman 30th Anniversary Edition game carousel on Rayman, PlayStation 1995, with Enhancements and Play Game prompts; same run, flip 1500"></p>
<p align="center"><img src="assets/screenshots/rayman30-choose-a-game.webp" alt="Rayman's Choose a Game save-slot menu with three empty slots; same run, flip 2700"></p>
<p align="center"><img src="assets/screenshots/rayman30-dream-forest-intro.webp" alt="Rayman level intro: The Dream Forest, Pink Plant Woods, seen through binoculars; same run, flip 3300"></p>
<p align="center"><img src="assets/screenshots/rayman30-pink-plant-woods-gameplay.webp" alt="Rayman on a vine in Pink Plant Woods with lives and ting counters drawn; same run, flip 3900"></p>

### MOUSE: P.I. For Hire reaches gameplay, in the dark

MOUSE: P.I. For Hire gets through its menus into first-person gameplay with a complete HUD, but most of the world is black and it runs at about 6 frames per second ([tracker #4556](https://github.com/mattias800/prosper/issues/4556)). The darkness is the defect, not the game's look.

<p align="center"><img src="assets/screenshots/mouse-pi-first-gameplay-dark.webp" alt="MOUSE: P.I. For Hire in gameplay: objective, compass and health badge over a scene that is black except for two wall lamps and a lit patch of floor; Linux prosper-app, RADV, interactive play by the owner, F9 grab"></p>

## 2026-10-05

### Space Adventure Cobra's world is back in gameplay

Space Adventure Cobra renders its in-game 3D again: the ship, the characters and the enemies, and the desert, rocks and deck around them ([issue #4508](https://github.com/mattias800/prosper/issues/4508), [issue #4519](https://github.com/mattias800/prosper/issues/4519)).

<p align="center"><img src="assets/screenshots/cobra-gameplay-4508-a-before.webp" alt="Space Adventure Cobra tutorial combat before the fix: flat silhouettes for the characters over a flat blue floor, no ship and no terrain; Linux prosper-app, RADV, cobra/reach-title-or-gameplay.pad, flip 4400"></p>
<p align="center"><img src="assets/screenshots/cobra-gameplay-4508-a-after.webp" alt="Space Adventure Cobra tutorial combat after the fix: the ship overhead, lit characters and enemies, dunes and rocks behind a metal deck; Linux prosper-app, RADV, cobra/reach-title-or-gameplay.pad, flip 4400"></p>
<p align="center"><img src="assets/screenshots/cobra-gameplay-4508-b-before.webp" alt="Space Adventure Cobra a few seconds later before the fix, still silhouettes over flat colour; Linux prosper-app, RADV, cobra/reach-title-or-gameplay.pad, flip 5000"></p>
<p align="center"><img src="assets/screenshots/cobra-gameplay-4508-b-after.webp" alt="Space Adventure Cobra a few seconds later after the fix with the full scene; Linux prosper-app, RADV, cobra/reach-title-or-gameplay.pad, flip 5000"></p>

### Summer Sports Games' track is terracotta again

The running track and the grass in Summer Sports Games look as they did before late September again; they had been rendering pale pink and washed out ([issue #4496](https://github.com/mattias800/prosper/issues/4496)).

<p align="center"><img src="assets/screenshots/summer-sports-ground-4496-before.webp" alt="Summer Sports Games javelin run-up before the fix: the track is pale pink with white speckles; Linux prosper-app, RADV, summer-sports/reach-gameplay.pad, flip 3000"></p>
<p align="center"><img src="assets/screenshots/summer-sports-ground-4496-after.webp" alt="Summer Sports Games javelin run-up after the fix: a terracotta track with white lane lines, HUD unchanged; Linux prosper-app, RADV, summer-sports/reach-gameplay.pad, flip 3000"></p>

### Unity menus, HUDs and story art are back in three titles

Greak, Alex Kidd in Miracle World DX and Summer Sports Games have their UI again: menu panels and logos, HUDs, dialogue boxes, intro text and Greak's hand-drawn story art ([issue #4429](https://github.com/mattias800/prosper/issues/4429)).

<p align="center"><img src="assets/screenshots/greak-menu-4429-before.webp" alt="Greak: Memories of Azur main menu before the fix: only the words Start, Settings and Credits over the forest, no logo and no button panels; Linux prosper-app, RADV, greak/reach-gameplay.pad, flip 1000"></p>
<p align="center"><img src="assets/screenshots/greak-menu-4429-after.webp" alt="Greak: Memories of Azur main menu after the fix with the Greak logo and the Start, Settings and Credits button panels; Linux prosper-app, RADV, greak/reach-gameplay.pad, flip 1000"></p>
<p align="center"><img src="assets/screenshots/greak-story-4429-before.webp" alt="Greak story screen before the fix: a black screen with only the subtitle line; Linux prosper-app, RADV, greak/reach-gameplay.pad, flip 5000"></p>
<p align="center"><img src="assets/screenshots/greak-story-4429-after.webp" alt="Greak story screen after the fix: the sepia hand-drawn battle illustration above the same subtitle; Linux prosper-app, RADV, greak/reach-gameplay.pad, flip 5000"></p>
<p align="center"><img src="assets/screenshots/greak-intro-4429-after.webp" alt="Greak hand-drawn intro cutscene after the fix, a lake at sunset with a distant tower; every intro frame was black before; Linux prosper-app, RADV, logo passed then no input, flip 1600"></p>
<p align="center"><img src="assets/screenshots/alexkidd-gameplay-4429-before.webp" alt="Alex Kidd in Miracle World DX first level before the fix: the level renders but there is no HUD and no dialogue box; Linux prosper-app, RADV, ppsa02664/reach-first-gameplay.pad, flip 4500"></p>
<p align="center"><img src="assets/screenshots/alexkidd-gameplay-4429-after.webp" alt="Alex Kidd in Miracle World DX first level after the fix with the lives and money HUD, the map scroll and a dialogue box; Linux prosper-app, RADV, ppsa02664/reach-first-gameplay.pad, flip 4500"></p>
<p align="center"><img src="assets/screenshots/alexkidd-intro-4429-after.webp" alt="Alex Kidd in Miracle World DX intro after the fix with its story text over the grass scene; the text was missing before; Linux prosper-app, RADV, ppsa02664/reach-first-gameplay.pad, flip 2000"></p>
<p align="center"><img src="assets/screenshots/summer-sports-hud-4429-before.webp" alt="Summer Sports Games javelin before the fix: bare Attempt and Speed labels with no panels or meter; Linux prosper-app, RADV, summer-sports/reach-gameplay.pad, flip 3000"></p>
<p align="center"><img src="assets/screenshots/summer-sports-hud-4429-after.webp" alt="Summer Sports Games javelin after the fix with the attempt panel, the speed meter and the foul marker; the track is still too pale, a separate older defect; Linux prosper-app, RADV, summer-sports/reach-gameplay.pad, flip 3000"></p>

All three are Unity games and share one vertex shader, byte for byte, that draws their UI images. A safety check that was extended to vertex shaders on October 2 refuses any shader that reads a buffer descriptor's bytes as plain numbers without a verified copy of them. This shader does no such thing, but prosper misjudged one instruction next to the descriptor as reading two registers instead of one, so the check fired and every draw using the shader was dropped: about 86,000 per run in Summer Sports. With that instruction sized correctly, none are dropped.

Summer Sports' track and grass are still too pale. That is a separate, slightly older defect ([issue #4496](https://github.com/mattias800/prosper/issues/4496)).

### Alex Kidd holds 60 fps

Alex Kidd in Miracle World DX used to settle at a random rate between 30 and 60 fps each time you played. Every frame, prosper was copying ~51 MB of finished images back from the GPU for a data copy that never needed them. It now holds the game's 60 fps cap, and Greak skips the same waste ([#4459](https://github.com/mattias800/prosper/pull/4459)). Summer Sports Games still pays most of it; that is next ([#4457](https://github.com/mattias800/prosper/issues/4457)).

## 2026-10-04

### GTA V's bank heist is fast again — mostly

A change on October 3 made GTA V's opening bank scene three times slower (about 9 → 3 fps): for every draw it re-analysed the whole shader from scratch, and for the few draws it was about to refuse anyway it first copied every render target back to the CPU, about 22 MB each time. Both are fixed; the scene now runs at about 6.5 fps, and the rest of the gap is being chased ([#3873](https://github.com/mattias800/prosper/issues/3873)).

## 2026-10-03

### Hollow Knight: Silksong's menu text is back

Every menu string in Silksong was missing; it now renders, from the title menu through profile select, the setup screens, the pause menu and the inventory ([tracker #4121](https://github.com/mattias800/prosper/issues/4121)).

<p align="center"><img src="assets/screenshots/silksong-title-menu-before.webp" alt="Hollow Knight: Silksong title screen before the fix: logo and selection cursors render but the Start Game, Options and Extras labels are missing; Linux prosper-app, recorded snaps route, flip 1398"></p>
<p align="center"><img src="assets/screenshots/silksong-title-menu.webp" alt="Hollow Knight: Silksong title screen after the fix with Start Game, Options and Extras and the 1.0.30021 version label; headless Linux prosper-app replay of the recorded snaps route, flip 1398"></p>
<p align="center"><img src="assets/screenshots/silksong-select-profile.webp" alt="Hollow Knight: Silksong Select Profile screen with four New Game cards numbered 1 to 4 and Back; headless Linux prosper-app replay of the recorded snaps route, flip 5519"></p>
<p align="center"><img src="assets/screenshots/silksong-brightness-setup.webp" alt="Hollow Knight: Silksong brightness setup with the Adjust brightness text, the Brightness 100% slider and Done; headless Linux prosper-app replay of the recorded snaps route, flip 6846"></p>
<p align="center"><img src="assets/screenshots/silksong-moss-grotto.webp" alt="Hollow Knight: Silksong, Hornet in Moss Grotto under the MOSS GROTTO area title with the HUD; Linux prosper-app, the owner playing"></p>
<p align="center"><img src="assets/screenshots/silksong-gameplay-hornet.webp" alt="Hollow Knight: Silksong gameplay, Hornet beside the shrine in Moss Grotto; Linux prosper-app, the owner playing"></p>
<p align="center"><img src="assets/screenshots/silksong-pause-menu.webp" alt="Hollow Knight: Silksong pause menu with Continue, Options and Quit to Menu; Linux prosper-app, the owner playing"></p>
<p align="center"><img src="assets/screenshots/silksong-inventory.webp" alt="Hollow Knight: Silksong inventory showing Hunter's Cloak and its description; Linux prosper-app, the owner playing"></p>
<p align="center"><img src="assets/screenshots/silksong-gameplay-credits.webp" alt="Hollow Knight: Silksong gameplay in Moss Grotto with the opening credit overlay; Linux prosper-app, the owner playing"></p>

### 007 First Light reaches its title screen

007 First Light now reaches its full title screen, with Bond's artwork and the “Press X to play” prompt rendering correctly ([tracker #4021](https://github.com/mattias800/prosper/issues/4021#issuecomment-5968286196)).

<p align="center"><img src="assets/screenshots/007-first-light-title-2026-10-03.webp" alt="007 First Light — complete title artwork and Press X to play prompt in the normal visible Linux prosper-app SDL/X11 window, captured near the end of a ten-minute run without input injection"></p>

### Hollow Knight: Silksong reaches gameplay

The owner has played Hollow Knight: Silksong and describes its gameplay visuals as nearly perfect, with some main-menu UI elements still missing ([tracker #4121](https://github.com/mattias800/prosper/issues/4121), [menu issue #4120](https://github.com/mattias800/prosper/issues/4120)).

### Silent Hill 2 renders its legal splash again

The normal Linux `prosper-app` route gets past the startup read failure and renders the legal splash; the earlier scheduled frame is black, and a correct title screen remains unverified ([tracker #4024](https://github.com/mattias800/prosper/issues/4024)).

<p align="center"><img src="assets/screenshots/silent-hill-2-apr-restored-legal-2026-10-03.webp" alt="Silent Hill 2 — readable legal splash and Wwise logo in the normal visible Linux prosper-app SDL/X11 window, without input injection or an overlay"></p>
<p align="center"><img src="assets/screenshots/silent-hill-2-apr-restored-early-black-2026-10-03.webp" alt="Silent Hill 2 — black scheduled prosper-app screenshot, armed at presentation 120 and written at 226, before the later legal-splash window capture; this is not title evidence"></p>

## 2026-10-01

### Silent Hill 2 renders its first-boot setup

A fresh Linux `prosper-app` run renders the warnings and setup screens through “settings saved,” then keeps displaying that screen; correct title rendering remains unverified ([tracker update](https://github.com/mattias800/prosper/issues/4024#issuecomment-5939095958)). The gamma page shows the game's supplied preview images, not rendered gameplay; all captures include the frontend FPS and alarm overlay.

<p align="center"><img src="assets/screenshots/silent-hill-2-setup-seizure-warning-2026-10-01.webp" alt="Silent Hill 2 — seizure warning on the fresh normal Linux prosper-app route"></p>
<p align="center"><img src="assets/screenshots/silent-hill-2-setup-content-warning-2026-10-01.webp" alt="Silent Hill 2 — content warning and its ordinary continue prompt"></p>
<p align="center"><img src="assets/screenshots/silent-hill-2-setup-language-2026-10-01.webp" alt="Silent Hill 2 — first-boot text and audio language settings"></p>
<p align="center"><img src="assets/screenshots/silent-hill-2-setup-graphics-priority-2026-10-01.webp" alt="Silent Hill 2 — first-boot graphics priority at the unchanged Quality default"></p>
<p align="center"><img src="assets/screenshots/silent-hill-2-setup-gamma-preview-2026-10-01.webp" alt="Silent Hill 2 — gamma setup with the game's supplied preview images, not a gameplay capture"></p>
<p align="center"><img src="assets/screenshots/silent-hill-2-setup-settings-summary-2026-10-01.webp" alt="Silent Hill 2 — first-boot settings summary before continuing"></p>
<p align="center"><img src="assets/screenshots/silent-hill-2-setup-settings-saved-2026-10-01.webp" alt="Silent Hill 2 — settings-saved Continue screen, retained in four later client-window captures"></p>

### Silent Hill 2 gets through its warning and menus

The first Linux `prosper-app` run rendered the warning screen, and manual input reached New Game; the early black capture came before the warning, while slow rendering and a later GPU hang still block a gameplay claim ([tracker #4024](https://github.com/mattias800/prosper/issues/4024)).

<p align="center"><img src="assets/screenshots/silent-hill-2-first-boot-black.webp" alt="Silent Hill 2 — the early, completely black frame-120 capture from prosper-app, before the warning appeared"></p>
<p align="center"><img src="assets/screenshots/silent-hill-2-warning.webp" alt="Silent Hill 2 — the expected content-warning screen in the Linux prosper-app window, with the frontend FPS and alarm overlay enabled"></p>

### The Messenger confirms the control run

The Messenger's control run worked well for the owner with the same Linux app binary; this unmodified `prosper-app` capture shows its opening artwork, before the manual play check ([tracker #1865](https://github.com/mattias800/prosper/issues/1865)).

<p align="center"><img src="assets/screenshots/messenger-control-2026-10-01.webp" alt="The Messenger — the opening artwork captured by prosper-app during the October 1 control run"></p>

## 2026-09-27

### Outer Wilds runs twice as fast once its texture cache can let go

No picture this time, just a measurement. The first-person forest went from about 5 to about 10 frames
per second. The texture cache filled up during the load and was then never allowed to evict anything,
so about sixty textures a frame were uploaded again into brand-new allocations. [#3873](https://github.com/mattias800/prosper/issues/3873)

## 2026-09-26

### The Messenger runs at 59.9 fps on the shipped path, and the renderer is 6.7% of it

No picture — measurements. Two numbers worth having: on the real windowed frontend with GPU
present active, The Messenger holds **59.9 fps** over 8,880 frames with only **6.7%** of wall clock
inside the renderer, and Astro Bot spends **9.4%**. So for both, the renderer is not the frontier.

One fix landed: the CPU render-target snapshot pool matched on exact size instead of capacity.
Re-measured on the shipped windowed path, Astro Bot does 24,991 pool copies at a **99.5%** hit rate
against 61.5% misses before. Shared code, no title in it.

Also a retraction, because it is the more useful half: an earlier finding here said readback was
68.5% of a backend call and forced half the flushes. That was measured on two harnesses that both
had GPU present *inactive*, and their agreement was mistaken for independence. On the shipped path
readback is 1 slot in 36,897.
[`RENDERER_ARCHITECTURE_GAPS_2026_09_25.md`](prosper/docs/gpu/RENDERER_ARCHITECTURE_GAPS_2026_09_25.md).

## 2026-09-23

### Blue Prince and Evergate get back pixels NVIDIA was dropping

On a 32-lane NVIDIA GPU some of these titles' 64-lane pixel shaders were still being skipped; they now
run as 64-lane waves with the upper half empty, as GTA V's already did. Blue Prince's hall gets its
bouquet back and Evergate's save-slot portals show their world. Each pair is the same binary with only
that switch changed. [#3797](https://github.com/mattias800/prosper/issues/3797).

![Blue Prince hall on Windows/NVIDIA, tier off: the table stands empty, tools/screenshot, blue-prince-hall route, t=501 s](assets/screenshots/blue-prince-hall-nvidia-partial-wave-off.webp)
![Blue Prince hall on Windows/NVIDIA, tier on: the bouquet is on the table, same route and time](assets/screenshots/blue-prince-hall-nvidia-partial-wave-on.webp)
![Evergate save slots on Windows/NVIDIA, tier off: empty portal frames, tools/screenshot, evergate-gameplay route sampled every second, t=25 s](assets/screenshots/evergate-save-slots-nvidia-partial-wave-off.webp)
![Evergate save slots on Windows/NVIDIA, tier on: each portal shows the crimson world, same route and time](assets/screenshots/evergate-save-slots-nvidia-partial-wave-on.webp)

Blasphemous 2 also stops dropping about one draw in twenty, and its picture does not change, which is what the
guard run wanted to see.

![Blasphemous 2 on Windows/NVIDIA, tier off, tools/screenshot, blasphemous2-gameplay route, t=445 s](assets/screenshots/blasphemous2-nvidia-partial-wave-off.webp)
![Blasphemous 2 on Windows/NVIDIA, tier on, same route and time](assets/screenshots/blasphemous2-nvidia-partial-wave-on.webp)

### Kena: Bridge of Spirits gets into its first level — and the world is not there yet

We now get *Kena* on Windows through New Game, difficulty, brightness, the level load and the intro narration to its first gameplay prompt — but the world behind that prompt draws black. [#3787](https://github.com/mattias800/prosper/issues/3787).

![Kena: Choose Difficulty, Windows screenshot.exe, scripts/kena/reach-first-gameplay-prompt.pad, t=160 s](assets/screenshots/kena-choose-difficulty.webp)
![Kena: brightness calibration, same run, t=220 s](assets/screenshots/kena-brightness-calibration.webp)
![Kena: intro narration after the first level loads, same run, t=290 s](assets/screenshots/kena-intro-narration.webp)
![Kena: the first gameplay prompt over a black world, same run, t=540 s](assets/screenshots/kena-first-gameplay-prompt-black-world.webp)


### Metaphor: ReFantazio reaches its title screen

We now reach the *Metaphor: ReFantazio* title screen and menu, and from there the storybook prologue. The stripes in the background are its movie layer, which does not decode correctly yet ([#3801](https://github.com/mattias800/prosper/issues/3801)). [#2876](https://github.com/mattias800/prosper/issues/2876).

![Metaphor: ReFantazio title screen with the NEW GAME / LOAD GAME / SYSTEM menu, tools/screenshot, scripts/metaphor/reach-title-screen.pad with the setup saved, t=40 s](assets/screenshots/metaphor-title-screen.webp)

![Metaphor: ReFantazio storybook prologue after NEW GAME, tools/screenshot, same route, t=65 s](assets/screenshots/metaphor-prologue.webp)

![Metaphor: ReFantazio SYSTEM page, "Unable to connect to the PlayStation Network", tools/screenshot, first-boot setup](assets/screenshots/metaphor-system-offline.webp)

### Outer Wilds reaches a title-start prompt

On a default Linux launch, *Outer Wilds* reaches “PRESS X TO START” over an animated starfield and
campfire scene. Visual fidelity, gameplay and speed remain unverified. [#3804](https://github.com/mattias800/prosper/issues/3804).

![Outer Wilds title-start prompt, unmodified Linux screenshot frontend capture at 60 seconds](assets/screenshots/outer-wilds-title-start.webp)

### GTA V's world renders on NVIDIA again

On Windows/NVIDIA the prologue bank was a HUD over black: the GPU runs 32 lanes where the game's
pixel shaders ask for 64, and all 187 such shaders were being dropped. They now run as 64-lane
waves that simply have their upper half empty. Same binary, same route, only that switch changed.
[#3464](https://github.com/mattias800/prosper/issues/3464).

![GTA V on Windows/NVIDIA before: HUD and radar over a black world](assets/screenshots/gta5-nvidia-partial-wave-before.webp)
![GTA V on Windows/NVIDIA after: the bank lobby, masked gunman, security door and counter, lit](assets/screenshots/gta5-nvidia-partial-wave-after.webp)
![GTA V on Windows/NVIDIA after: the same lobby with the Go to the guard prompt](assets/screenshots/gta5-nvidia-partial-wave-after-guard.webp)

The route's graphics-mode press is not deterministic: these runs landed on **Performance RT**, and a
later one on Performance. The world renders in both.

![GTA V Display settings on a fresh save: Graphics Mode reads Performance RT](assets/screenshots/gta5-route-fresh-save-performance-rt.webp)

## 2026-09-22

### Kena: Bridge of Spirits reaches its main menu

We now reach the *Kena: Bridge of Spirits* main menu on Windows — its logo movie was waiting on an AvPlayer start call prosper had never registered. The 3D background behind the menu does not draw yet. [#3781](https://github.com/mattias800/prosper/issues/3781).

![Kena: Bridge of Spirits main menu, Windows screenshot.exe default launch, t=60 s](assets/screenshots/kena-main-menu.webp)

### Windows can now decode the movies titles feed it one frame at a time

No picture yet, and that is the honest part. `sceVideodec2` on Windows used to refuse every stream,
so *Dragon Quest VII*'s VP9 movies could only ever be black; it now decodes VP9 and H.264 through
Windows' own codecs, byte-identical to ffmpeg on test streams. On this Windows box the title itself
still dies before its first movie in every run, so the in-game frame is still owed.
[#2983](https://github.com/mattias800/prosper/issues/2983).

## 2026-09-20

### hle_service.cpp was fifteen Sony libraries in one file; now it is five files

No picture — a structural one. To find `sceAvPlayerStart` yesterday you grepped a 6,394-line file.
Today you open `src/hle/video/avplayer.cpp`. The same for save data, the on-screen keyboard, video
decode and the NP/online family, each landing in the folder that already held its own helpers.
**6,394 → 1,470 lines, 77% out**, no behaviour changed: every split was checked by rebuilding the
original file byte for byte from the pieces. [#3735](https://github.com/mattias800/prosper/issues/3735).

## 2026-09-19

### Two of Sonic's skipped compute dispatches now run, and the picture does not move

No picture — a null, and a useful one. Two Cyber Space dispatches that the compute backend was
refusing as "layered images" now run, and the replayed frame comes back **byte-identical to before**
across all 46 outputs. So whatever is still missing from that world, it is not these dispatches. [#657](https://github.com/mattias800/prosper/issues/657),
[#2790](https://github.com/mattias800/prosper/issues/2790).

### GTA V's world is back; Sonic's world is visible

The project owner confirms that GTA V's world renders properly with
[#3731](https://github.com/mattias800/prosper/pull/3731), and Sonic Frontiers now shows its world too.
Sonic still has shader failures; this is visible progress, not complete rendering compatibility.

### The renderer has been living in the test directory

No picture — a measurement. `tests/fixtures/render_runner.h` is not a test fixture: it is prosper's
offscreen Vulkan backend, 12,702 lines of it, and the shipping frontend calls into `prosper::test::`
185 times. It is also 21.6% of everything this repository parses of its own source. Two more numbers
from the same pass: three functions hold 11.8% of the emulator, and eighty-two hold 31.1% of it, out
of 5,684. [The plan](prosper/docs/architecture/REFACTOR_PLAN_2026_09.md).

## 2026-09-17

### …and now we know which one step is missing

No picture — the frame below is still the one that renders. Following that capture through
the commands that actually consume it: the last two draws of the frame read a full-screen surface
that **nothing in the frame ever wrote**, because the one compute pass that writes it is declined by
the recompiler. That is why the world comes out at 0.9% brightness instead of absent — the scene is
being combined with a term that is missing rather than failing to draw.
[#2790](https://github.com/mattias800/prosper/issues/2790),
[#3713](https://github.com/mattias800/prosper/issues/3713).

### Sonic Frontiers' Cyber Space world is rendered — it just never reaches the screen

The game has been filed for weeks as "gameplay reached, world black". It is not black: prosper draws
the whole level, correctly textured and lit. This is one of prosper's own render targets, pulled out
of a frame captured while the on-screen picture was a HUD over pure black.

![Sonic Frontiers — Cyber Space rendered into prosper's render target](assets/screenshots/sonic-frontiers-cyberspace-world-in-target.webp)

What reaches the display buffer in that same frame is 0.94% non-black: the ring counter, the timer
and the boost gauge, over nothing. So the frontier moves from "the world does not render" to "the
rendered world does not reach the guest's display buffer" — see [#2790](https://github.com/mattias800/prosper/issues/2790).

### Half of everything prosper asked the operating system was the same four questions

No picture — same frames, less work getting to them. Every frame, prosper asks the system whether a
handful of debugging switches are turned on, and it asks once per drawn object rather than once. On
a four-minute run of *Grand Theft Auto V* that came to **33.9 million** questions, and the answer is
the same for all of them, because nothing turns a switch on halfway through a frame. Asking once per
batch of work instead removes **48%** of them.

The reason nobody had simply remembered the answers before is the interesting half. Some of these
switches are flipped by the test suite while it runs, and a remembered answer would make those tests
quietly stop testing anything — they would still pass, on the old answer, and say nothing. So the
rule here is narrower: remember the answer for the length of one batch of work, and go back to
asking the moment you step outside one. A test that flips a switch between two batches still sees it.

The same session also killed one of its own theories. A 16 KB block of state the shader interpreter
saves at certain branches looked like it explained the biggest cost in the profile; counting showed
it saves nothing at all at least 95% of the time. That measurement is kept and the code built on the
theory was thrown away.

## 2026-09-15

### A tuning number from a different graphics card was costing us a fifth of the frame rate

No picture — same frames, more of them. A ceiling that decides whether prosper bothers comparing a
compute result against the previous one was set to 2 MiB, which is smaller than every 4K image the
games actually produce, so the comparison never ran and every result was copied out to the game's
memory whether it had changed or not. The 2 MiB came from a real measurement — on a **discrete**
graphics card, where that comparison has to cross the PCIe bus. On the machine this is developed on
the GPU shares memory with the CPU and the comparison is nearly free. Deriving the ceiling from the
hardware instead of fixing it: **Sonic Frontiers 23.8 → 28.8 fps, Grand Theft Auto V 19.7 → 21.6**,
and 143 GB a minute of image copying that simply stops happening. Only on machines whose GPU shares
memory with the CPU — a desktop with a separate graphics card keeps the old setting, which is still
the right one there.

### The thing we thought was slow was 10 milliseconds

No picture. We have spent a while assuming CPU tiling — rearranging a compute result into the layout
the game expects — was a big cost on Sonic Frontiers. Splitting the timer that measures it: the whole
stage is 6,551 ms across a minute, of which **6,541 ms is a memcpy and 10 ms is the tiling**. The
tiling had already been moved onto the GPU and nobody had re-measured. What is actually expensive is
copying the finished result into the game's own memory and re-protecting it, which is now written down
as [#3683](https://github.com/mattias800/prosper/issues/3683) with the numbers behind it.

### Sonic Frontiers got 10% faster by not asking the same question 253 million times

No picture — the frame looks identical, which is the point. Every time prosper wanted to know
whether the guest had touched a watched texture it re-walked every page of that watch, and on a 63 s
Sonic Frontiers route that came to **253 million page visits across 444,024 questions, to find 16
that had actually changed**. The same route also tested all 189 live watches against every GPU write
— 65 million comparisons to find 6,639 real overlaps. Both now answer from an index, and the title
runs at 26.2 fps where it ran at 23.8, repeated in two interleaved pairs.

## 2026-09-14

### Uncharted was drawing all along — into shaders we had filled with zeros

No picture: this one still renders nothing, and the reason it renders nothing changed four times in
a day. *Uncharted: Legacy of Thieves* folded **zero** draws because our `sceAgcDcbJump` packet was
one dword wider than the hardware packet it stands for, so the guest's chain link never fit and
every command after it was lost. Behind that, prosper was **zeroing every shader in the title**: the
engine issues a CP DMA of each shader's code onto itself through L2 — cache maintenance whose
correct effect is nothing at all — and we read it as a fill with zero. Behind *that*, its shaders
declare no resources at all and reach everything through a pointer chased out of a table, which our
emitter had no rule for. Draws folded went from 0 to a million, every graphics shader now compiles,
and the renderer runs on every submit. The screen is still black, because the thing that composites
it is a compute chain we still refuse.

### The save-unmount call that unmounted whatever was there

No picture: this is a defect nothing on screen ever showed. `sceSaveDataUmount2` read none of its
arguments, so a title asking prosper to unmount one mount point had `/savedata0` discarded instead
and was told it succeeded. Finding the fix meant establishing the call's shape first, and it is not
the obvious one -- the mount point is the SECOND argument, the first is a flags word, which a live
capture of *Dead Cells* settled in one run. Thirty-four of the sixty-one local dumps call it.
Details in [#3666](https://github.com/mattias800/prosper/issues/3666).


### Uncharted's job threads were reading another thread's TLS

No picture for this one — *Uncharted: Legacy of Thieves* still renders nothing. But it now survives
its own boot instead of dying a second in, and mounts its real content archives, so the finding is
worth writing down. Its Naughty Dog job system starts fibers on the main thread and lets worker
threads pick them up, and prosper's import stubs stash the calling thread's guest thread pointer on
the guest stack. Those assumptions are incompatible: the worker returns out of a stub frame the main
thread pushed, installs the main thread's TLS, and from then on every thread-local the guest reads is
somebody else's. The job system asked "which worker am I?", got -1, indexed its per-worker array 128
bytes backwards, and dereferenced the padding it had poisoned itself. Details in
[#3615](https://github.com/mattias800/prosper/issues/3615).

## 2026-09-13

### Cheaper preparation, more GPU comparisons

GTA retains its lit bank, while Sonic still shows its HUD over a missing world; the
[combined performance measurements](prosper/docs/gpu/SHADER_KEY_PREPARATION_2026_09.md) show cheaper
preparation and higher observed Sonic presentation rates, with more memory retained.

*Linux `prosper-app` with FPS overlay: Sonic gameplay route, then GTA Performance Story; legacy/new
keys, capacity controls and final defaults are identified below.*

![key-legacy-sonic](prosper/docs/screenshots/3407-resource-key-legacy-sonic.webp)
![key-default-sonic](prosper/docs/screenshots/3407-resource-key-default-sonic.webp)
![capacity-current-512-sonic](prosper/docs/screenshots/3407-resource-capacity-current-512-sonic.webp)
![capacity-current-256-repeat-sonic](prosper/docs/screenshots/3407-resource-capacity-current-256-repeat-sonic.webp)
![final-defaults-sonic](prosper/docs/screenshots/3407-resource-final-defaults-sonic.webp)
![key-default-gta](prosper/docs/screenshots/3407-resource-key-default-gta.webp)
![key-legacy-gta](prosper/docs/screenshots/3407-resource-key-legacy-gta.webp)
![final-defaults-gta](prosper/docs/screenshots/3407-resource-final-defaults-gta.webp)

### Making room for exact comparisons

Sonic retains its known black world and HUD, while GTA retains the lit Performance Story bank;
[the cache comparison saving repeats, without an established FPS gain](prosper/docs/gpu/COMPUTE_BUFFER_IDLE_RESIDENCY_2026_09.md).

*Linux `prosper-app`, Sonic gameplay route: census, policy control/enabled, then former/new defaults.*

![Sonic black world and HUD, residency-census-sonic](assets/screenshots/3407-residency-census-sonic.webp)
![Sonic black world and HUD, idle-control-sonic](assets/screenshots/3407-idle-control-sonic.webp)
![Sonic black world and HUD, idle-enabled-sonic](assets/screenshots/3407-idle-enabled-sonic.webp)
![Sonic black world and HUD, default-control-sonic](assets/screenshots/3407-default-control-sonic.webp)
![Sonic black world and HUD, default-enabled-sonic](assets/screenshots/3407-default-enabled-sonic.webp)

*Linux `prosper-app`, GTA Performance Story route: former defaults, then new defaults.*

![GTA lit bank, default-control-gta](assets/screenshots/3407-default-control-gta.webp)
![GTA lit bank, default-enabled-gta](assets/screenshots/3407-default-enabled-gta.webp)

### A correct comparison still needs correct write order

An overlapping private output could make a later “unchanged” result skip a necessary write;
new executed buffer/image guards expose the error and the shared planner now preserves the last
writer. [Evidence and the unsuccessful comparison-policy trials](prosper/docs/gpu/COMPUTE_HOSTED_WRITEBACK_2026_09.md).
Sonic before/after retains its known black world/HUD; GTA retains the lit Performance Story bank.
No FPS or audio improvement is established.

![Sonic before](assets/screenshots/3619-before-sonic.webp)
![Sonic after](assets/screenshots/3619-after-sonic.webp)
![GTA after](assets/screenshots/3619-after-gta.webp)

### Less CPU work for shared mip tails

Sonic's affected compute dispatch falls from 4.06 to 2.21 ms while its known black world remains;
GTA retains the bank scene ([measurements and limits](prosper/docs/gpu/MIP_TAIL_LAYOUT_2026_09.md)).

*Linux Sonic gameplay route, scalar then separable mip layout; the missing world is not fixed.*

![Sonic black world and HUD with scalar mip-tail layout](assets/screenshots/3407-tail-off-sonic.webp)
![Sonic black world and HUD with separable mip-tail layout](assets/screenshots/3407-tail-on-sonic.webp)

*Linux GTA Performance Story route, scalar then separable layout; presentation rate is unchanged.*

![GTA bank scene with scalar mip-tail layout](assets/screenshots/3407-tail-off-gta.webp)
![GTA bank scene with separable mip-tail layout](assets/screenshots/3407-tail-on-gta.webp)

## 2026-09-12

### Keeping texture snapshots without another copy

GTA retains its bank scene while a bounded ownership transfer removes most snapshot-copy work;
Sonic retains its known black world and HUD ([measurements and limits](prosper/docs/gpu/TEXTURE_SOURCE_SNAPSHOT_2026_09.md)).

*Linux `prosper-app`, GTA Performance Story route: snapshot transfer off, then on.*

![GTA bank scene with snapshot transfers disabled](assets/screenshots/3407-snapshot-off-gta.webp)
![GTA bank scene with snapshot transfers enabled](assets/screenshots/3407-snapshot-on-gta.webp)

*Linux `prosper-app`, Sonic gameplay route: transfer off, then on; neither captures correct world rendering.*

![Sonic black world and HUD with snapshot transfers disabled](assets/screenshots/3407-snapshot-off-sonic.webp)
![Sonic black world and HUD with snapshot transfers enabled](assets/screenshots/3407-snapshot-on-sonic.webp)


### GTA's bank scene survives another small texture-conversion saving

GTA V shows the same bank scene before and after packed GPU retile; Sonic still shows its known
black world with a visible HUD ([measurements and limits](prosper/docs/gpu/GPU_RETILE_PACKED_2026_09.md)).

*Linux `prosper-app`, GTA Performance Story gamepad route: extension off, then on.*

![GTA bank scene with the packed extension disabled](assets/screenshots/3407-packed-off-gta.webp)
![GTA bank scene with the packed extension enabled](assets/screenshots/3407-packed-on-gta.webp)

*Linux `prosper-app`, Sonic gameplay gamepad route: extension off, then on; neither captures correct world rendering.*

![Sonic black world and HUD with the packed extension disabled](assets/screenshots/3407-packed-off-sonic.webp)
![Sonic black world and HUD with the packed extension enabled](assets/screenshots/3407-packed-on-sonic.webp)

## 2026-09-11

### Alex Kidd's world had no colour on Windows, and the reason was one missing line of SPIR-V

This is the kind of fix worth a paragraph, because it moves every title and it was hiding behind a
platform. *Alex Kidd in Miracle World DX* rendered its level in full colour on Linux and as a black
field with a pixel-perfect HUD on Windows — the same build, the same route. Guest shaders are
translated from AMD machine code, where `Inf` and `NaN` mean exactly what the hardware says they
mean, but a Vulkan shader does not promise that unless it asks. AMD's driver preserved them anyway;
NVIDIA's, free to assume they never happen, folded the game's own `sign()` helper — which multiplies
by infinity on purpose — down to zero. That answer fed the colour-grading table the whole scene is
graded through, the table came out black, and so did the world. The HUD is drawn after the grading
step, which is why it survived and made the picture look like a compositing bug. Every recompiled
shader now asks for the exact float semantics it was written against.

Before, on Windows/NVIDIA:

<p align="center"><img src="assets/screenshots/alex-kidd-black-world.webp" alt="Alex Kidd in Miracle World DX — the world composited to black behind a correct HUD and dialogue box"></p>

After, same machine, same route:

<p align="center"><img src="assets/screenshots/alex-kidd-inf-preserve.webp" alt="Alex Kidd in Miracle World DX — Mt. Eternal rendering in full colour at 1920x1080"></p>


### GTA V's Performance-mode route had been choosing a different setting entirely

![GTA V Settings, old route: the Controls pane, with Show Controls For changed to In Aircraft](assets/screenshots/gta5-route-wrong-pane-controls-aircraft.webp)

![GTA V Settings, fixed route: Display highlighted, Graphics Mode set to Performance](assets/screenshots/gta5-route-display-graphics-mode-performance.webp)

Both pictures are the same route at the same point of the same build, minutes apart: the first is
what it actually did on this machine, the second is what it was supposed to do. The route spelled
each press as a window of display flips, which only states a duration at the flip rate it was tuned
on -- and the menu ran at a third of that rate here, so presses meant to last 0.15 s lasted up to
0.84 s, the title's key repeat walked the highlight past Display, and a Left meant for Graphics Mode
changed a controls setting instead. Nothing errored; GTA V simply ran in Fidelity with ray tracing
while the session was recorded as a Performance run. Presses can now say "hold 0.15 seconds from
flip 2272" and mean it on any host.
### Our own frame-pacing instrument was understating the frame rate by up to 40%

The flip-pacing report's headline fps was a mean over intervals it had silently filtered, and
the filtered fraction differs from run to run: on the #3379 A/B it read 44.1 vs 59.2 fps where
the truth was 57.8 vs 97.9, which made the pacing fix below -- in fact holding 96% of its
target -- look like it had missed by a quarter. It now counts flips over the wall clock.

### Games were running up to three times too fast, and it was the monitor's fault

prosper completed a game's page flip the instant it was ready instead of holding it to the 60 Hz the
game asked for, so on a high-refresh monitor the game simply simulated faster -- 3x on a 180 Hz
panel. It now holds each flip to the rate the title itself requested. No picture: this one you can
only see by watching something move at the right speed.

### And it could blame a shader for a pixel that arrived by copy

Same tool, adjacent defect, different cause. A copy, blit or resolve reaches RenderDoc's pixel
history the same way a clear does — it passes, and no test was evaluated — so a blit landing black
was the last "passing draw" and came back as `SHADER_WROTE_BLACK`. It now names the copy instead —
but only when the copy can be shown to have changed the pixel, because RenderDoc lists every copy
on a target in the history of *every* pixel of that target, covered or not. The known-answer control
now blits into its own finished target, from a two-colour source, because black over black is
invisible to a self-check that only reads pixels.

### The pixel-history tool could tell you a shader wrote black when it knew nothing at all

No picture for this one. `pixel_history.py` is what we reach for when a pixel is the wrong colour,
and RenderDoc marks a value it has no data for by stamping `0xdeadbeef` into it — which decodes,
through the float view, to a colour whose brightest channel is exactly `0.0`. So "I have no
information" was being reported as `SHADER_WROTE_BLACK`, sending the reader to resource binding and
shaders over a pixel the instrument could not read. It now says `VALUE_UNKNOWN` and names what it is
missing.

### One of the five “sheared triangle” titles renders perfectly

![Evergate title screen, Windows/NVIDIA, native 1920x1080](assets/screenshots/evergate-title-screen-windows-nvidia.webp)

Evergate is the worst case on #3374's list of five rung-6 Unity titles that draw their correct art
through huge sheared triangles — reported there as a whole frame of white and orange shear with the
backdrop showing underneath, frozen. On Windows/NVIDIA it is the picture above, animating, across 130
samples. Two candidate causes died on the way: the capture harness, and the RectList fourth-corner fix
that landed after the measurement — reverting that one changes nothing, so it is not what fixed this.
The remaining suspect is Linux/AMD, which this machine has no GPU to test.

### Two titles that could not boot at all now boot, and neither needed a renderer change

*FINAL FANTASY TACTICS – The Ivalice Chronicles* killed itself about a second into every launch. It
was one call: `sceKernelMprotect` with an address that is not 16 KiB aligned, which prosper handed
to the host verbatim and the host refused. The title reads that refusal as fatal and walks all the
way back out of `main`. It now runs, streams its own textures and plays audio — no picture yet, and
that is the next thing.

*NINJA GAIDEN 4* went from a crash nine log lines in to printing its own `Runtime as started` and
bringing up video-out at 1920x1080. It needed the last missing member of the PS5 memory-pool API, and
then told us something worth knowing: it reads its stack canary through a variable prosper had bound
to a block of prosper's own machine code.

## 2026-09-10

### BlazBlue Entropy Effect X was stuck on its publisher logos because one mount point did not exist

The PS5 gives every game four places to read and write: `/app0`, `/temp0`, `/savedata0` and
`/download0`. prosper mapped the first three and quietly let the fourth through unmapped, so a guest
opening it got a host path that does not exist and every access failed. This title opens it ten times
while starting up; *The Messenger*, which reaches gameplay, never opens it at all — which is what
made the difference findable. It is served empty, which is the honest answer: no downloaded content
is present, and that is true of every local dump.

![BlazBlue Entropy Effect X title screen at 1920x1080, the game logo inside its cyan ring with CONTINUE and SETTINGS](assets/screenshots/blazblue-entropy-effect-x-title.webp)

[#3496](https://github.com/mattias800/prosper/issues/3496).

### Darksiders II's intro movie was being cut in half down the diagonal

The PS5 draws a full-screen rectangle by handing the GPU only **three** of its corners and letting
the hardware work out the fourth. Vulkan has no such primitive, so prosper derives that corner
itself — and it assumed the three always arrive in the same order. Darksiders II's video blit sends
them in a different one, so the corner prosper computed landed off-screen and half the movie was
never drawn. The corner is now identified from the geometry instead of from a fixed position, which
is the same answer wherever the old assumption held.

![Darksiders II's intro movie before the fix: the picture is cut corner to corner, everything below the diagonal black](assets/screenshots/darksiders2-intro-fmv-rectlist-half.webp)

![The same moment of the same movie now: the whole cliff, the tree trunks, the cloaked figure and the lantern glow all present](assets/screenshots/darksiders2-intro-fmv-complete.webp)

![Darksiders II's legal and title screen at 3840x2160, logo and licensing text complete](assets/screenshots/darksiders2-legal-screen.webp)

[#3507](https://github.com/mattias800/prosper/issues/3507).

## 2026-09-09

### Two title screens NVIDIA was throwing away, and the proof that lets us keep them

PS5 shaders often ask for a 64-lane wave. NVIDIA's fragment stage only offers 32 and no extension
changes that, so prosper was dropping every shader that asked — and a dropped fragment shader takes
its draws with it. That is why Evergate's title screen was a logo on an empty void and Alex Kidd's
was menu text on bare wallpaper, on Windows, while both were fine on AMD.

The fix is not a switch, it is a proof. For each shader prosper now works out whether answering its
wave vote over two 32-lane groups instead of one 64-lane wave could change a single pixel. Usually it
cannot — the guest is testing a constant-buffer scalar every pixel agrees on — and those shaders now
run. The ones where it could still keep the strict contract and are still dropped.

Each pair below is the same route and the same frame, with `PROSPER_STRICT_FRAGMENT_WAVE_WIDTH=1` the
only difference.

![Evergate's title screen with the strict wave contract: the logo, "Press any button" and the Stone Lantern mark floating on an empty purple void](assets/screenshots/evergate-title-wave64-strict.webp)

![The same frame with the proof: the seed-pod tree on its cliff, the cloud bank, the beam and the standing stones all present](assets/screenshots/evergate-title-wave32-proved.webp)

![Alex Kidd in Miracle World DX with the strict wave contract: the wallpaper pattern on black, no key art and no menu panel](assets/screenshots/alexkidd-title-wave64-strict.webp)

![The same frame with the proof: Alex mid-punch, both dragons, the game logo and the full menu on its orange panel](assets/screenshots/alexkidd-title-wave32-proved.webp)

Alex Kidd's *world* is still wrong on this machine, and it is a different defect — the wave width
makes no measurable difference to it either way.
[#3479](https://github.com/mattias800/prosper/issues/3479).
### Five new games, and three of them died the same way

Five titles were added to the library and booted for the first time. *Syberia - The World Before*
got furthest by a distance — its title screen and main menu render, and the audio is clean from the
first second, over a splash that is still black. Three of the other four never presented a frame,
and all three died of one thing: a kernel call prosper had never registered, answering "success"
while writing nothing, so the guest read its own uninitialised stack as an address.

### The argument that proved it was in the guest's own registers

*NINJA GAIDEN 4* asks the kernel to reserve address space, and prosper's unregistered stub told it
that worked without ever handing back an address. Rather than assume the call's shape from a
published signature, we registered it as a probe that logs and does nothing — and the next call in
the log asks to commit memory at address zero. That zero is the reservation that never came back,
and a few instructions later it is the null the title crashes on. The crash is gone; the title now
runs for two minutes without faulting and still draws nothing, which is a different and later
problem. [#3502](https://github.com/mattias800/prosper/issues/3502)

## 2026-09-06

### Thirty-one cores watched one core convert a 4K video frame

The intro's largest single cost turned out to be a per-texel conversion loop running on one core out
of thirty-two — and the helper that spreads exactly this kind of loop across cores was already in the
same file, used thirteen times elsewhere and once inside this very chain, just never applied to these
six. Wiring them up halves the compute time, and giving the texture staging copy the same treatment
takes the intro from 3.6 to 4.7 fps on top of the mapping fix below. Still six times slower than it
needs to be, for a reason that is architectural rather than a missed optimisation:
[#3407](https://github.com/mattias800/prosper/issues/3407).

### Sonic Frontiers got faster, and the GPU was never the problem

At 3.3 fps the GPU was busy **5.4%** of the time — it was idle, waiting for us. Nearly a third of
the frame was page faults, and they turned out to be `amdgpu` faults on a *GPU buffer mapping*:
every texture upload mapped its staging buffer, memcpy'd 33 MB into it, and unmapped, so all 8192
pages faulted back in on the next frame. Keeping the mapping alive halves the per-frame texture
binding cost, 1082 ms to 520 ms, and lifts the frame rate about 6%. Two wrong hypotheses died on
the way, both recorded in [#3405](https://github.com/mattias800/prosper/issues/3405).


### We can now ask a black pixel why it is black, and get an answer

Four causes produce an identical black pixel — nothing drew there, something drew and was rejected,
the shader ran and computed black, or the shader computed a colour and the store lost it — and they
send you to four different files. `tools/pixel_history/` names which one, in a single call, per
event. It is validated against a construction whose answer is known in advance, and that control has
already caught two things we had assumed about RenderDoc and were wrong about — including it
reporting a *neighbouring* draw's colour as the shader output of a draw whose fragment never ran.
We would have believed both on a game capture.

## 2026-09-05

### The sheared Unity titles were never sheared — the build directory was

Five games we had filed as rendering their levels through torn triangles turn out to render
perfectly. The owner played two of them and said so; every re-measurement since agrees, including the
one command the original report was built on. What produced the broken pictures was a build directory
that had been reused across branch switches for days, and every experiment we ran lived inside it, so
every experiment agreed with every other one. Two conclusions built on top of it have been withdrawn.

The lesson is cheap to state and was expensive to learn: a defect that reproduces perfectly in one
worktree and has no witness anywhere else is a defect in that worktree.


### Nineteen draws go missing on this machine's graphics driver, and it is the driver's doing

Follow-up to the entry below, and this one has no picture — the result is a pair of counts. On the *New
Joe & Mac* frame we captured, **nineteen of its eighty-six draws paint nothing at all on this machine's
AMD driver and paint correctly on a software one**, the same nineteen every run. We had left it open
whether the fault was the driver's or ours, since both run shaders we generate. It is not ours: the same
driver returns four different pictures from one unchanged four-vertex draw where the software one returns
the same picture twenty times, and a shader nobody here wrote fails the same way. Whether those missing
nineteen are the whole of the shear is a separate question, and still open — they are far too few pixels
to cover the frame.


### Four sheared Unity titles already render correctly — the shear is decided by the graphics driver

*New Joe & Mac*, *Asterix & Obelix: Slap Them All!*, *Rugrats: Adventure in Gameland* and *Summer Sports
Games* all draw their scene art through huge sheared triangles on this machine's AMD driver. We captured
one frame of each and replayed it offline through a different Vulkan implementation, with no change to
prosper and no change to the captured frame — and all four come back recognisable — three of them cleanly, and Summer
Sports with a grey form still sweeping the upper right that we cannot tell apart from its stadium roof —
so the geometry, the indices and the textures were right all along and something about how the frame is *executed* takes them apart.
Which side is at fault is not settled in this entry; the one above it settles it. Filed on #3374; the
reproduction takes three seconds.

These pictures are **offline replays of a captured frame, not live runs** — the software Vulkan device
is far too slow to play on, so this is diagnosis rather than a rung change.

![New Joe & Mac level 1 on this machine's AMD driver: the art is all there, smeared into triangular shards](assets/screenshots/joe-mac-shear-radv.webp)

![The same captured frame replayed on a software Vulkan device: twin palms, volcano, flower bank, Joe, and the full HUD](assets/screenshots/joe-mac-correct-lavapipe.webp)

![Asterix's forest level on the AMD driver: Asterix stretched into a band across the top of the screen](assets/screenshots/asterix-shear-radv.webp)

![The same frame on the software device: Asterix on the path, both portraits with their health and rage gauges, the score and TOP score](assets/screenshots/asterix-correct-lavapipe.webp)

![Rugrats' nursery on the AMD driver: Tommy shredded into vertical streaks](assets/screenshots/rugrats-shear-radv.webp)

![The same frame on the software device: Tommy at the playpen gate, complete](assets/screenshots/rugrats-correct-lavapipe.webp)

![Summer Sports Games' javelin event on the AMD driver: the stands sheared into grey slabs, the hoarding and the takeoff zone gone](assets/screenshots/summer-sports-shear-radv.webp)

![The same frame on the software device: the Summer Sports Games hoarding, the yellow and purple takeoff zone, the throw reticle and the packed stands. The grey form across the upper right is still there and is probably the stadium roof, but we have not confirmed that. Downscaled from the native 3840x2160 capture](assets/screenshots/summer-sports-correct-lavapipe.webp)

Evergate is the exception, and worth showing for that: its blown-out white frame comes back blown out on
the software device too, so that half is ours whatever happens to the streaks over it.

![Evergate on the AMD driver: a blown-out white and orange frame with diagonal streaks across it](assets/screenshots/evergate-shear-radv.webp)

![The same frame on the software device: the streaks are gone and the blow-out is not](assets/screenshots/evergate-still-blown-out-lavapipe.webp)


### Khazan stops dying eight seconds in, and starts drawing the wrong thing instead

The First Berserker: Khazan aborted at 8.6 seconds of every boot with "PS5 Out of Memory". It was not
short of memory: two functions in a library we do not implement were left unregistered, so prosper
answered them with *success* and never filled in the answer they asked for — and the game read
whatever happened to be on its stack as a count, multiplied it by sixteen, and asked its allocator
for 244 terabytes. Telling it "not implemented" instead keeps the guest alive for the full two
minutes we gave it. What it draws is not the game yet: a yellow quadrant, then this gradient, which
it holds.

![Khazan composites a brown gradient where the picture should be](assets/screenshots/khazan-composite-gradient.webp)

![An earlier frame: red and green pinned to maximum over the top-left quarter](assets/screenshots/khazan-composite-yellow-quadrant.webp)

### Space Adventure Cobra reaches its menu and its desert level again

We now reach Cobra's main menu and its opening desert level, from a route that until tonight produced
a single black frame for its whole run.

![Space Adventure Cobra's main menu at 1920x1080: a red planet against a starfield, Cobra standing at the right in his blue suit and teal cape, and the menu list part-way through its animate-in, showing NEW GAME and the beginning of MULTIPLAYER](assets/screenshots/cobra-main-menu.webp)

![The opening desert level: the lit glass walkway across the bottom of the frame, golden dunes and dark rock outcrops behind it, and a character silhouette on the sand. Large translucent blue polygons are smeared across the middle of the frame and there is a dark band along the horizon -- both are real defects, not compression](assets/screenshots/cobra-desert-level.webp)

`sceAvPlayerJumpToTime` — the call a game makes to move a video to another point — was repositioning
the movie correctly and never telling the game the seek had landed. Cobra waits fifteen seconds for
that message, gives up, and never asks for another video frame, so its opening movies never played
and nothing after them was reached. Most of the games here that seek a video wait for the same
message.

The second picture is the honest one: the level draws, and it draws wrong. Its automatic guard is
still red. ([#2899](https://github.com/mattias800/prosper/issues/2899))

## 2026-09-04

### Stray's world is not going missing on the way to the screen — it arrives, and rounds to black

No picture worth showing: the frame is still the menu over black. The finding is what sits behind it.
We had assumed the game built its picture in one place and copied it to the buffer the screen reads,
and that we were losing the copy. Measuring every render target this time, rather than only the
first, says otherwise — the two display buffers are themselves render targets, attached to passes
that carry draws. Nothing is being lost in transit. What the existing pixel traces
already showed, and what this reframes, is that the world's colour reaches the end of the pipeline so
faint that storing it rounds it to zero. So the question stops being "where did the picture go" and
becomes "why is it arriving that dim", which is a much better question to be stuck on.

### RenderDoc works on prosper now, and the first capture was a beautiful picture of the wrong thing

No picture — or rather 56 of them, all useless. RenderDoc has been installed the whole time and
unusable, because it only starts a capture on a *keypress* and every agent here runs headless.
prosper now drives its in-application API itself, so a capture aims at a frame ordinal like F8 and F9
do. The first working one held zero draws: prosper runs two Vulkan devices, and asked to pick,
RenderDoc took the one that only presents. Details in [#3321](https://github.com/mattias800/prosper/issues/3321).
### The compute half of that same round trip was doing it too

No picture, and the headline is a null. #3309 pooled the *graphics* side's 63 MiB scratch buffers;
the compute side was still allocating one per dispatch, for the same surfaces, at the same size.
Measured here: 14.4 ms to allocate and fill 64 MiB against 3.1 ms into a buffer that is already
mapped — and pooling it **did not move Stray's frame rate at all**, because the surfaces that
actually dominate this route average 19.5 MiB, under the threshold where that penalty exists.
What the same runs did settle is where to look next: compute **setup** turns out to be the larger
half (51.1 s against 46.8 s of writeback, over 62,556 dispatches) and nobody had ever measured it,
and 247 GiB of full-surface snapshot copying happens because a class of dispatches writes about a
quarter of a surface and has to bring the other three quarters in first.
[#3307](https://github.com/mattias800/prosper/issues/3307)

### Two thirds of Stray's biggest render cost was the allocator, not the work

No picture. The largest single leaf in a capture of Stray's 9.76 fps title screen is the graphics
frontend's texture materializer, 1110 of 5020 ms, and 84% of it turned out to be one surface: a 4K
HDR intermediate that a compute dispatch rewrites every frame and the renderer decodes back out of
guest memory every time it is sampled.
The part worth reading is what that decode was spending — it built two 63 MiB scratch buffers per
reference, and past glibc's mmap threshold that is not an allocation but sixteen thousand page
faults and a munmap, so **17.8 of the 26.0 ms was the allocator and the kernel rather than the
detile**. The buffers are pooled now and the tiled source is read where it already lives, because
guest memory is mapped 1:1 and copying it only ever produced a second address for the same bytes.
That leaf went 1110 ms to 498, and the title screen from **9.76 to 11.55 frames a second** — the
picture is unchanged, which is the point.
[#3309](https://github.com/mattias800/prosper/pull/3309)

### The line that said the texture was missing was printing the wrong field

No picture. Stray's title screen renders its menu over black, and five image samples report their
descriptor unresolved; the reject line prints four provenance fields, all empty, which everyone
(including this lane, at first) read as "the texture is not there". Four of the five sites also say
the shader never wrote the register the descriptor lives in — which means none of those four routes
could have fired, so the emptiness restated the question instead of answering it. The route that did
run was the one field the line never printed, and in three of the four it had found something the
whole time: a constant buffer sitting at exactly the requested register, thrown away for being the
wrong kind of thing without a word in the log.
[#3126](https://github.com/mattias800/prosper/issues/3126)
[#1634](https://github.com/mattias800/prosper/issues/1634)
### Stray was refusing a compute kernel over a register it had not read yet

No picture — the kernel still does not run, and the reason it was skipped is the interesting part.
One of Stray's title-screen compute programs died four dwords in, on `v_lshl_add_u32 v11, s14, 3, v0`
— its own "which thread am I" arithmetic. The instruction was never the problem: we have lowered it
for months. The problem was `s14`, which this shader uses as the workgroup id *and*, 153 dwords
later, as somewhere to park M0 while it does something else. Our containment for that parking spot
was marking the register unreadable at every block in the shader, including the first one — so the
kernel was refused at instruction four for something it does at instruction 157. It now reasons about
which saves can actually reach a given block — and The Plucky Squire turned out to have a kernel
failing on the byte-identical instruction at the byte-identical address, which also advances. Neither
game looks any different yet; both kernels stop a little further along.
[#3308](https://github.com/mattias800/prosper/issues/3308)

## 2026-09-03

### The frozen frame that gave five pictures now gives one, 3,875 times running

No picture, and the number is the point. #2945 is the smallest reproduction we have of the
renderer's nondeterminism — one captured frame, replayed offline, coming back different every few
runs. Re-measured overnight it did not vary once: 3,875 replays across two captures, two builds and
two Vulkan drivers, over a 1.75-hour window, against a recorded 5-distinct-hashes-in-15 a
fortnight ago.
The verdict is still not "fixed", because the bare-Vulkan control that reproduces the same defect
with no prosper code in the process stayed quiet too — and a quiet window looks exactly like a
repaired renderer, so the new campaign tool reports UNDECIDED and names the two things it cannot
tell apart.
[#2945](https://github.com/mattias800/prosper/issues/2945)

## 2026-09-02

### The same thing was true of every compute dispatch, and the doc said that half was already right

No picture again. The note we filed while fixing the graphics readback said the compute backend was
one of the two places in the tree that already got this right — it isn't: the barrier it has is on
the comparator's one-word flag, not on the dispatch results that become guest memory. Deleting the
new barrier leaves a 439-assertion compute test, including a byte-exact image writeback, entirely
green.
[#3249](https://github.com/mattias800/prosper/issues/3249)

### The five hazards nobody could see, and two instruments that were answering wrongly

No picture. Vulkan's synchronization validation had never run anywhere in this project, and switching
it on found five real hazards — including a mip chain being cleared and copied into with nothing
ordering the two writes, whose corruption would have looked exactly like the black level the clear is
deliberately there to produce. Two env-gated diagnostics turned out to be misusing Vulkan too, and
both were misreporting because of it: the geometry probe was arming on shaders it could not capture
and calling the resulting silence "the draw produced no primitives", and the draw-isolation pass was
naming a culprit draw while re-rendering under different state from the pass it was isolating.
[#3248](https://github.com/mattias800/prosper/issues/3248)

### Every frame we have ever read back was read without asking the GPU to hand it over

No picture, and that is the finding: on this hardware a readback with no host-availability barrier
comes back looking perfectly correct, so nothing has ever complained. Deleting the barrier we just
added leaves the pixel check green and only the structural check red — and Vulkan's synchronization
validation, which is armed and reporting five other hazards in the same run, cannot see it either,
because it has no way to watch the CPU read a mapped pointer.
[#2944](https://github.com/mattias800/prosper/issues/2944)

### The one setting that made compute validation cheaper was the one our own test binary could not survive

No picture. Cached compute sources are proven unchanged by a full byte compare unless a cheap
page-protection watch has been armed first, and the only setting that measurably armed them crashed
`test_game_compute` — because that binary tells the watch layer it has a SIGSEGV handler and never
installed one. So the mechanism was untestable in the harness that would have proved it, and the crash
read as a defect in the emulator. The harness now installs the handler, and a census inside the decision
reports what each setting actually buys.

### A guest asking to sleep for 584 years was served in zero milliseconds

No picture — the finding is that prosper's guest sleeps saturate a hostile interval to the largest
unsigned nanosecond count, and the clock underneath then reads that as a *signed* one and hands back
a deadline in the past. So the clamp written to stop a long sleep becoming a short one produced the
shortest sleep there is. Fixed alongside `select()`-as-sleep, which was the last guest sleep still
resolving on Windows' ~15.6 ms scheduler tick.
[#3038](https://github.com/mattias800/prosper/issues/3038)

### On Windows, every `sinf` the guest ever called returned whatever was left lying in xmm0

No picture — this one is Windows-only and invisible on the box we develop on. The import trampoline
that converts a guest call to the host ABI moved integer registers and nothing else, so a float
argument, everything behind it, and every float *return* were wrong: 78 functions, most of them the
maths library. It now builds the conversion from each handler's own declaration, and a new test
executes the real trampoline bytes across the ABI boundary on any machine.
[#2955](https://github.com/mattias800/prosper/issues/2955)

### The "exotic" image instruction blocking a Stray draw was an ordinary one, spelled differently

A three-dword `image_load_mip` had been rejecting a whole Stray fragment shader, and the extra dword
looked like an unknown packet. It is RDNA2's NSA address encoding: the same `[x, y, mip]` the
two-dword form carries, with each address naming any register instead of the next one along — so the
bug was our rule about how many address dwords an instruction may have, not the instruction. The
same fix also stopped refusing textures small enough that their entire mip pyramid fits in one tile.
[#3237](https://github.com/mattias800/prosper/pull/3237)

### The shader-conformance scanner stopped carrying its own copy of the RDNA2 decoder

No picture in this one — the finding is that `shader_histo` has been reading past the end of an
array on every eboot with an undecodable instruction, and segfaulting outright on 4 of the 55 local
dumps. Its hand-written list of RDNA2 format names went one entry short when `VOP3P` was added to
the enum, so `VOP3P` printed as "UNK" and `Unknown` indexed off the end
([#3229](https://github.com/mattias800/prosper/issues/3229)).

We found it while deleting a different copy of decoder knowledge: `shader_conformance/scan.py`
carried a Python port of the recompiler's instruction-length rules so it could tell an image
instruction from an operand dword that looks like one. It now calls prosper's real decoder instead
([#3184](https://github.com/mattias800/prosper/issues/3184)). The port turned out to be exactly
right — 11,266 real shaders out of the dump library, 199,521 image instructions, zero disagreements
— which is the point: a copy that is correct today is still the one nobody updates tomorrow.

### Every async-compute indirect dispatch a PS5 game makes was being thrown away

No picture — this one is invisible until you look for it, which is the point. `sceAgcAcbDispatchIndirect`
hands prosper the *address* of its dispatch arguments, not an offset, because the async-compute ring
has no base register to offset from; we were sharing the graphics ring's builder, which kept 32 bits
of that address and threw the rest away. Astro Bot's world map lost a full-screen lighting pass to it
on every boot, and so would any other title that dispatches from the async queue.
[#3218](https://github.com/mattias800/prosper/issues/3218)

### Astro Bot's world map is lit, and no longer takes the GPU down with it

The world map now renders and keeps animating for the whole run, where before it froze on a white
screen a minute in — that freeze was a RADV device reset, and it is gone (0 submission failures
against 65, 62 and 57 on three control runs).

![Astro Bot at 3840x2160, the world map 90 s into a default launch: a deep-space field of stars and drifting pale-blue shards, light shafts crossing the frame, coloured confetti and green fragments down the left edge, all of it animating](assets/screenshots/astro-bot-worldmap-lit.webp)

![The same run at 150 s: the camera has moved, a large white-and-red framed panel now fills the lower half and the starfield continues behind it -- the frame is still changing, not frozen](assets/screenshots/astro-bot-worldmap-lit-later.webp)

This is what the same route showed before, at the same moment — the frozen frame after the reset:

![The control run at 150 s: a completely white frame. The GPU was reset at around 75 s and every frame after it is this same picture](assets/screenshots/astro-bot-worldmap-device-reset-frozen.webp)

The cause was one line of binding policy. When a guest compute program uses GDS, the recompiler
hard-codes descriptor binding 127 for it — but prosper's binding assignment renumbered every
resource in the table, that one included, so the emitted shader asked for binding 127 and the
runtime table no longer had it. The descriptor check correctly refused the pair and the dispatch was
declined, every time, for the life of the process. Five of Astro Bot's compute programs were
disabled that way on every boot, one of them the pass that builds the per-tile light lists — so the
world-map pixel shader was handed an arena of nothing but zeros, and because its walk stops on
`0xffffffff` rather than on zero, an empty list is an infinite one. The shader looped until the
driver killed the device. [#3214](https://github.com/mattias800/prosper/issues/3214)

The geometry is blown out white in places and the lighting is not yet right — that is the next thing.


### Astro Bot's world-map GPU hang is one loop in the pixel shader, and we can now point at it

No picture: the world map still renders only the nebula backdrop. What is new is that the hang has
a mechanism instead of a suspect. The draw that kills the GPU was named by its *vertex* program, but
that program has no loop at all — it is 8 straight-line blocks. Its *pixel* partner is a 136,875-word
module with exactly one loop, the state machine prosper builds for shaders whose control flow it
cannot structurize, and that loop never ends: capping it at 4,096 iterations takes a deterministic
53-device-loss run to zero, while capping it at a million leaves the crash exactly where it was.

A new per-loop cap then narrowed it further, to one of the four loops inside that shader — a
per-screen-tile walk down a linked list of lights that is supposed to stop at `0xffffffff` and never
does ([#3193][i3193]).

[i3193]: https://github.com/mattias800/prosper/issues/3193

### An F9 capture now owns the whole mip chain, so the fetch that stops Sonic Frontiers can be studied offline

No picture — this one is a tool. Compute images carry the guest's declared mip chain since
[#3048][i3048], but `gpu_replay` did not: a capture owned the *level* the descriptor named, and a
tiled chain stores level zero last, so every other level sat below the captured range and replay
fell back to a single-level image with `IMAGE_LOAD_MIP` still refused. Captures now own the whole
allocation, and the offset that was already in the file turns out to say exactly how much of it
lies below the descriptor's address — so no new format version was needed
([#3202][i3202]). A bundle grabbed before this still declines, visibly, rather than fetching
levels it does not have; re-grab the frame.

[i3048]: https://github.com/mattias800/prosper/issues/3048
[i3202]: https://github.com/mattias800/prosper/issues/3202

## 2026-09-01

### The shader that hangs Astro Bot's world map can now be pulled out of a run by name

No picture — this one is a tool. Astro Bot's GPU reset was narrowed to one vertex program,
`0x5008efd00` ([#3193][i3193]), and then the obvious next step turned out to be impossible: the
successful-shader dump named its files by content hash, so "give me the shader at that address" had
no answer. It does now — the guest address is in the filename, and `PROSPER_SHADER_DUMP_PROGRAM`
narrows a 4K run to one program ([#3196][i3196]).

Pointed at Astro Bot, it produced that program's raw RDNA2 and four SPIR-V variants over a single
guest stream. All four validate, so whatever hangs the GPU is not malformed SPIR-V. Why it hangs is
still open; the bytes to answer it with are one command away instead of unavailable.

[i3193]: https://github.com/mattias800/prosper/issues/3193
[i3196]: https://github.com/mattias800/prosper/issues/3196
### Astro Bot's world map stops killing the GPU, and the draw that does it has a name

No picture: what the world map renders is still the nebula backdrop we already published. What
changed is that the run no longer dies there.

Loading the world map took the whole GPU down — a driver-level hard recovery, after which every
frame was the same frozen picture for the rest of the run. The message blamed a compute program,
but that program was just the first thing to fail *after* the device was already gone. It was a
single **draw**, and there was no way to ask which one: prosper could decline a compute program by
name but not a graphics one. It can now, and bisecting thirty-two candidates took four runs — with
one draw declined, a five-minute run has zero device losses and keeps producing new frames the whole
way. ([#3193](https://github.com/mattias800/prosper/issues/3193))

### The three getenv calls the profiler pointed at were the three we could not fix

No picture — this one is pure CPU time. `getenv` costs 1.24% of Blue Prince's gameplay frame
because a per-draw guard like `if (getenv("PROSPER_GFXLOG"))` rescans the whole environment block
for every draw, to answer a question whose answer never changes.

The interesting part is what the sweep found. Every one of the four call sites [#3094][i3094]
nominated as the obvious fix turns out to be unsafe to cache: three are armed at runtime by tests
that toggle them between phases, and caching those does not make a test fail — it makes it go
*vacuous*, still printing `[ok]` against a stale value. A fourth class is worse, because no gate
can currently see it: `gpu_replay` re-applies a whole allowlist of renderer switches once per
bundle submit, through a variable rather than a literal. So the sweep became a screening problem
rather than a mechanical one. Forty-two sites across the renderer backend, the draw executor and
the live frontend now read once instead of per draw, measured at 30% fewer `getenv` calls across
the render test suite, and the sites are pinned so they cannot quietly grow back.

[i3094]: https://github.com/mattias800/prosper/issues/3094

### The compute path waits 19-38% of its wall clock on a fence, and pipelining it cannot help

No picture — this is a negative, and an expensive one to have found the slow way.

Three UE titles spend a fifth to a third of their wall clock inside `vkWaitForFences` on the compute
path, with `vkQueueSubmit` at about 1% everywhere. That reads as an obvious win: stop waiting on each
dispatch, overlap them, take the time back. A dispatch ring was built for it and works correctly.

It buys nothing, for a reason no tuning changes. On these routes the guest submits roughly **one
dispatch per batch** — 23,294 dispatches across ~23,400 batches on *Stray* — and the drain at the end
of each batch is mandatory, because the guest may read its own memory as soon as the submit returns.
Every slot is emptied immediately after it is filled, so the ring never overlaps anything. Throughput
moved 67.5 → 68.5 fps, which is noise; the only real effect was less variance.

The falsification is written down rather than the code being merged, because a default-off switch
whose own measurement says it can never fire is worse than no switch. What is *not* ruled out is
deferring across batches — that is where the sized win still lives, and nobody has tried it.

### The Stray vertex shaders that "the recompiler can't compile" compile fine

No picture — this one is a correction, not a rung.

Two of Stray's title-screen vertex shaders are dropped at a vertex attribute fetch, which reads like
a missing shader lowering. It is not: the instruction is implemented, the stage has its resource
table, and the fetch's descriptor is the only thing missing. The shader builds that descriptor by
dereferencing a user-data pointer that is outside the eight-register window the pipeline actually
loads, so the pointer it reads is the tail of the previous descriptor — the same `0x0004dfac…` value
[#305](https://github.com/mattias800/prosper/issues/305) has been chasing on two other UE4 titles.
Stray is the third, and the first where one replay shows both halves. The reject line now says which
of those two stories it is, so the next reader does not have to re-run the game to find out.

### Stray's missing full-screen draws are not a missing opcode — they are a missing wave

No picture: the shader still does not compile, and a black frame is not progress evidence. But the
thing it is waiting for turned out to be much larger than the reject line said.

Two of Stray's dropped title-screen draws are full-screen, and both die in one vertex program that
opens with a cross-lane `v_mbcnt` prosper refuses in a vertex stage. Satisfying just that instruction
with a throwaway probe moves the failure exactly ten instructions, onto an LDS write: the program is
not a vertex shader at all but a merged NGG geometry threadgroup, doing vertex compaction with shared
memory, three barriers, cross-wave prefix scans and lane reads. It needs eight wave/workgroup
primitives, and `v_mbcnt` is only the first one in program order.

A Vulkan vertex stage has no shared memory and no promise that a subgroup is the guest's wave, so
there is nothing correct to lower this onto — the honest destination is a mesh shader. The reject now
says which instruction actually disqualified the program instead of pointing at a lowerable one.
([#3135](https://github.com/mattias800/prosper/issues/3135))

## 2026-08-31

### Stray's splash runs 66% faster, and the title screen now holds 65 fps

No picture: the title screen still renders black, so there is nothing new to look at yet. But the
sequence in front of it stopped crawling.

One 4K surface was being de-swizzled from scratch thousands of times — 241 GiB of tiling work in
under two minutes — because DCC-compressed textures were barred from the compute image cache. The
bar was checking the wrong thing: nothing on that path ever reads the compression metadata it
inspected, so the cache could have held those textures all along. Five detiles now do what 3,860 did.

Splash goes 37 → 62 fps; carried through to the title screen, a run averages 65. ([#3150](https://github.com/mattias800/prosper/pull/3150))

## 2026-08-30

### Stray's black title screen is not a loading failure — the data arrives, then leaves

No picture in this one: the title screen still renders black, so there is nothing new to look at. But
we now know what is *not* wrong, and that took four instruments.

The 4K background reads its texture from the game's pak. That read works. It delivers the bytes
byte-for-byte — verified by re-reading each destination immediately after the write and `memcmp`ing
it against the source, 21,499 of 21,499 writes on the title route — and a plain `dd` of the pak from
outside the emulator agrees with what landed in memory, exactly. Sixty-five seconds later, when the
shader samples that same address, it is entirely zero. Another surface is already zero **two seconds**
after its write, and stays zero across five samples and 152 seconds.

So something reclaims these ranges between load and use, and the pak reader — where this
investigation spent its first day — was never the place to look.

Two things nearly sent us the wrong way, and both are worth repeating. We argued the read finished
first because it appeared 1,428 log lines earlier; that is not evidence at all, since those lines come
from different threads sharing one stderr. And the write-verifier initially compared *counts* of
non-zero values rather than the values themselves, so it would have called a completely different
buffer a match — and it passed its own mutation test while doing so. Both are now recorded as
instrument traps, because the failure that survives a green test is the expensive kind.

[#3142](https://github.com/mattias800/prosper/issues/3142)

## 2026-08-29

### Tactics Ogre: Reborn comes back from 25 days of black

<p align="center"><img src="assets/screenshots/tactics-ogre-title-restored.webp" alt="Tactics Ogre: Reborn — the illustrated prologue map of the Valerian Isles with a subtitle line"></p>

One save-data call did it. `sceSaveDataDirNameSearchPs4` was registered in #2302 and answered
`NOT_FOUND` instead of the old success — a well-argued change whose own commit message noted it was
"not observed being CALLED at any boot depth reached so far". This title calls it, once, and on the
error it drew a single frame and then waited forever.

Nine automated bisect steps over 700 commits found it. The fix answers the question the way the PS5
sibling already does: zero hits, written explicitly, and success.
[#3124](https://github.com/mattias800/prosper/issues/3124)

### Grand Theft Auto V renders its world again

A regression took GTA V's lighting for a day — the bank heist still drew, but unlit and under a grid
artifact. Restored.

<p align="center"><img src="assets/screenshots/gta5-prologue-bank-restored.webp" alt="Grand Theft Auto V — the prologue bank interior in full colour, the masked gunman in a red plaid shirt, water cooler, holiday cards and radar"></p>

The cause was one line, and the reason it got through is worth more than the fix. #3093 made every
HTILE write discard retained depth, to cure Blue Prince's black frame. It checked GTA and cleared
it on **peak colour coverage — 99.78% in both arms** — but a world drawn with no lighting still
covers 99.78% of the frame. The metric could not see the defect it was chosen to rule out.

Restoring the exception fixes GTA and leaves Blue Prince exactly where it was: 0.2085 non-black in
both arms, the same figure #3093 called healthy. There was never a trade-off between the two titles.

Two hypotheses died on the way, both by measurement rather than argument. A "uniform HTILE plane
means a fast clear" discriminator was checked before being written and is false — GTA's writes are
6,500/6,500 uniform and Blue Prince's 62,000/62,000, all-zero, zero transitions, indistinguishable.
So we still do not know why two identical-looking writes need opposite handling.
[#3121](https://github.com/mattias800/prosper/issues/3121)

## 2026-08-29

### Unbound: Worlds Apart was never rendering-broken — it was reading a stale save

Its whole intro cinematic plays in full colour once the run gets a save directory of its own; the
black screens we had been reading as a broken composite came from a leftover save on the shared box
that made the title resume into a state it draws nothing for.

![Unbound: Worlds Apart at 3840x2160 — a sunlit village clearing in the intro cinematic: thatched huts strung with orange bunting, tall trees and drifting fireflies, pink mushrooms in the foreground grass, the small red-cloaked character at the right, and a prompt reading Press Square to skip](assets/screenshots/unbound-worlds-apart-intro-cinematic-village.webp)

![Unbound: Worlds Apart at 3840x2160 — the title screen held for the full 200 s of a default launch with no input: the UNBOUND / Worlds Apart wordmark over a dark forest lit by fire, a cloaked figure at the left, the Cross prompt below and the Unreal Engine logo in the corner](assets/screenshots/unbound-worlds-apart-title-screen.webp)

The title screen also renders continuously now — 40 of 40 samples across 200 s, where the survey a
week ago caught it on about 9%.

## 2026-08-28

### Dragon Quest VII reaches the field

The field HUD is live — minimap, party status, the Pilchard Bay banner — and the player is standing
in the harbour rather than watching it.

![Dragon Quest VII Reimagined at 3840x2160: the player character stands outside a harbour house with an orange quest marker over its door and a rowing boat beached to the right, foliage and a cliff on the left. The circular minimap sits at bottom-left and the party block at bottom-right reads Lv.1, HP 22, MP 7. Colour is badly degraded — the buildings are blown to white and the ground crushed to navy — but the scene is structurally complete](assets/screenshots/dragon-quest-vii-pilchard-bay-gameplay.webp)

![Dragon Quest VII Reimagined: the Pilchard Bay location banner appearing as the player enters the area, with the field HUD live. The world behind it is largely lost to the composite collapse](assets/screenshots/dragon-quest-vii-field-hud.webp)

![Dragon Quest VII Reimagined: the same harbour after a left-stick window — the quest-marker house that stood centre-left is now upper-right, a cliff face has entered from the left, and the minimap has scrolled to match. The player has walked](assets/screenshots/dragon-quest-vii-walked-to-cliff.webp)

The colour is plainly wrong, and depending on the run a quarter to a half of the frames still lose
the world to the composite — geometry and the HUD are fine; it is the lit-material shading that is
broken.
Nothing was blocking control, though: the opening chapter is simply very long, and every route we
had gave it about forty confirms before deciding it was a wall.

### Blue Prince is back

Master had been rendering a pure black frame; the title screen and its desk of curiosities are
whole again, and the fix costs GTA V nothing.

![Blue Prince title screen: the BLUE PRINCE logo over NEW GAME and SETTINGS on the left, and a dark study on the right with a globe, a red paper crown on a stack of books, an hourglass, a violin, a pocket watch and blueprints spread across a desk](assets/screenshots/blue-prince-title-restored.webp)

One line in the GTA V rendering foundation stopped prosper from discarding a depth buffer when the
guest rewrote its HTILE metadata with identical bytes — sound-looking, because identical bytes ought
to mean nothing changed. But prosper never writes rendered HiZ back into that guest plane, so the
plane is a constant the game keeps rewriting, and "unchanged" was equally true of Blue Prince's
per-frame depth *clear*. Its depth was never cleared, stale depth rejected every piece of geometry,
and the screen went black. ([#3089](https://github.com/mattias800/prosper/issues/3089))

## 2026-08-27

### Tomb Raider's world really is textured now

Croft Manor's assault course — brickwork, sandstone, mossy wooden platforms, gravel, ivy, Lara, and
Winston bringing the tea.

![Croft Manor assault course: Lara on wooden platforms with moss, red brick and sandstone walls, gravel ground, ivy and trees under a bright sky, Winston carrying a tea tray at the left](assets/screenshots/tomb-raider-croft-manor-assault-course.webp)

The decode cache was validating 262144 of 90177536 bytes — 0.29% — of the 256-layer world atlas, so
a decode taken while the atlas was nearly empty was reused all run and the walls wore whatever had
been in that memory earlier.
[#2998](https://github.com/mattias800/prosper/issues/2998)


### Windows audio: the underruns are not a pacing bug

Every title crackles on Windows and only on Windows, and the obvious cause — the sink hands the
sound card too little cushion — is wrong. Blasphemous 2's guest produces **84 audio grains a
second against the 187 that continuous playback needs**, so the device queue holds zero bytes at
53% of the moments it is sampled, however carefully the sink paces the half it does get.

Holding a deeper cushion, which is the fix everyone reaches for first, measures *worse*: 69%
empty, matching the pre-fix pacer it was meant to improve on. Removing the pacing makes the
guest deliver less often, not more.

No picture — this one is a number. #3072 has the hunt.


### ~~Tomb Raider's world is textured~~ — RETRACTED, that was a loading screen

**This entry was wrong and its picture is withdrawn.** The image published as Croft Manor's textured
brickwork was the game blitting its own pre-rendered loading picture, `2/PIX/HD/MANSION.DDS` —
pixel-identical to the checked-in capture (mean abs diff 0.02/255, 100% of pixels within 8/255).
Displaying a full-screen 2D image requires no world rendering at all, so it never showed what it was
captioned as showing. The project owner spotted it; no automated check did, and none could have.

It is left here rather than deleted because the blog's own rule is that it records what was claimed
and when. Recorded as instrument trap 230 — it looked *better* than the emulator could plausibly
render, and that is the tell.

![The genuine render of the same level: geometry correct but every surface a flat cream colour](assets/screenshots/tomb-raider-croft-manor-untextured.webp)

![Tomb Raider II title screen: Lara's model, the logo, game-select thumbnails and the Lara's Home menu entry](assets/screenshots/tomb-raider-title-screen-tr2.webp)

[#325](https://github.com/mattias800/prosper/issues/325) · [#2998](https://github.com/mattias800/prosper/issues/2998)


### What "the wrong surfaces" actually looks like

Lara's Home, and every wall and floor is wearing something real from elsewhere in the game — her
passport, the Game Boy collectibles, an inventory document page.

![Croft Manor interior: walls tiled with Game Boy console artwork and a UK passport page, the floor covered in a document reading THIS PAGE IS RESERVED FOR OFFICIAL OBSERVATIONS, Lara silhouetted in the centre](assets/screenshots/tomb-raider-croft-manor-interior-wrong-textures.webp)

The textures decode correctly and the geometry is right; the wrong content is being selected.
[#2998](https://github.com/mattias800/prosper/issues/2998)


### The Messenger's first level runs at about 156 fps, not 24

Windowed and uncapped on current master — the charter's long-standing "roughly 24 FPS" predates a
change to how frames reach the screen and has not described this title since July.

![The Messenger's opening: an 8-bit sunset over the ocean, the great tree, the Messenger on a plank platform, and a dialogue box reading "Demon army this and magic scroll that, nothing's happened in centuries, so why are we still hiding?"](assets/screenshots/messenger-first-level-windowed-2026-08-27.webp)

That is a presented rate rather than a count of new frames, so treat it as an upper bound.
[#3083](https://github.com/mattias800/prosper/issues/3083)


### A frame checker that would have called Stray's working menu "nothing rendered"

No picture in this one, because the finding *is* the picture we nearly got wrong. A classifier we
were about to rely on downsamples frames before counting colours — and at 160x90 a 4K frame loses
white menu text on black entirely. It reported Stray's main menu, with START GAME / SETTINGS /
CREDITS and a legible build stamp on it, as flat black with 61 colours. One edit away from writing
that title up as not rendering.

The replacement checks frames at full size, and the thing it looks for is a HUD or notice drawn over
a world that never appeared — which is what separates "this title renders nothing" from "this title
is at rung 2". Pointed at every screenshot in the repo it finds four, three of them the Sonic
Frontiers and Metaphor frames already on record as exactly that.

It also refuses to guess above that line. Coverage and colour count cannot tell a logo from a scene:
in our own screenshots a flat Gameloft splash covers more of the frame than The Messenger's title
art, and that title art uses 36 colours against the splash's 2,159.
[#3059](https://github.com/mattias800/prosper/pull/3059)
## 2026-08-26

### Grand Theft Auto V renders its world

The prologue bank heist on a default launch, with the game's own Performance graphics mode selected —
until now the HUD and radar drew over nothing.

![Bank lobby: a hostage face-down with her hands raised, wrapped presents stacked behind her, floor markings and overhead light reflections](assets/screenshots/gta5-prologue-bank-lobby.webp)

![Bank interior: the masked gunman in a red plaid shirt, a water cooler, holiday cards pinned to the wall, radar bottom-left](assets/screenshots/gta5-prologue-bank-interior.webp)

Gameplay runs at a few frames a second, and the texture path is most of the frame.
[#1873](https://github.com/mattias800/prosper/issues/1873)


### Tomb Raider's world stopped being a pile of shards

Croft Manor now renders with correct geometry — same route, same scene, same build, before and after.

![Croft Manor before the fix: the world shattered into stretched triangles](assets/screenshots/tomb-raider-world-before-index-fix.webp)

![Croft Manor after the fix: steps, walls, hedges and trees all correctly shaped, with Lara and Winston](assets/screenshots/tomb-raider-gameplay.webp)

Surfaces are still untextured — that is the next thing. [#2990](https://github.com/mattias800/prosper/issues/2990)

### The fps counter works now, and it can tell a frozen picture from a running one

`--fps` read `no frames published yet` for the whole life of every real game boot, on every platform.
It now shows the presented rate and the rate the picture actually *changes* at, and says
`picture not changing` when those disagree -- which is what a hung title looks like from outside,
since a frozen picture still presents at 60.

No picture: it is a number on a HUD, easier to see by running `--fps` than to photograph.

### Tomb Raider I-III Remastered boots for the first time, and reaches its title screen

We now reach the rendered Tomb Raider I title screen. This title had never been launched in prosper
before today, and it needed no code change at all — only a pad route to clear the game's own 40-page
EULA, which Cross refuses to accept until you have scrolled to the last page.

![Tomb Raider I-III Remastered — the Tomb Raider I title screen](assets/screenshots/tomb-raider-title-screen.webp)

## 2026-08-25

### GRIS has sound now

GRIS used to run in complete silence — no title music, no intro-movie audio, no gameplay music.
The game was asking the console's audio hardware to decompress its music, and prosper was quietly
dropping every single one of those requests. The requests are answered now: the intro movie plays
with its soundtrack, and the music keeps playing through gameplay for the whole session.

No picture for this one — it's audio. Start GRIS and listen.

## 2026-08-23

### Metaphor: ReFantazio can read its own font now, and the first thing it wanted to say was hello in twelve languages

<p align="center"><img src="assets/screenshots/metaphor-language-select.webp" alt="Metaphor: ReFantazio — the language-selection screen: twelve languages listed in white serif type over black, English highlighted with a blue brush-stroke, the list reading English, Deutsch, Español (España), Español (Latinoamérica), Français, Italiano, Português, Русский, 日本語, 中文(繁體), 中文(简体), 한국어"></p>

<p align="center"><img src="assets/screenshots/metaphor-loading-mascot.webp" alt="Metaphor: ReFantazio — the loading screen's winged fairy perched on an open book, drawn in blue and red over black in the lower right corner"></p>

Sony's font library has a call that draws one letter and then tells you how big the letter it drew
was; prosper had never implemented it, so it politely reported success and left the answer blank.
The game read the blank — whatever the last function to use that piece of stack had left behind,
which happened to be 285,196,807 — decided its letters were two hundred and eighty-five million
pixels wide, ordered a texture that size, got one that was never really built, and divided by its
zero pixel format. Five seconds into every boot, forty minutes of tracing away from the font code.

The fix is not a better number, because there is no honest number to invent: it is a real
rasterizer. The game hands us its own 180 KB font file when it starts, so prosper now reads that
file and draws the actual outlines out of it — which is why the Cyrillic, Japanese, Chinese and
Korean above are all correct. Nothing here is a guess; it is the game's own typeface
([#2951](https://github.com/mattias800/prosper/issues/2951)).

The same change made two facts measurable that had only been suspicions. *Sonic Frontiers* and
*Sonic Origins* both name this font library in their binaries, so it looked like a plausible cause
for Sonic Origins' missing wordmark — but neither title imports a single function from it, and
counting is what settled that rather than argument. And Astro Bot, which imports fifty-four of
them, was quietly missing one all along.

### Metaphor: ReFantazio was byte-reversing four gigabytes of its own heap

No picture — the frames it now produces are still black. We had been telling the game about memory
it could not actually reach, and it handled the resulting refusal by asking its endian converter to
byte-swap "however many bytes I just read", which was the error code. It now loads its assets,
opens its audio and publishes frames before dying of something else
([#2934](https://github.com/mattias800/prosper/issues/2934),
[#2951](https://github.com/mattias800/prosper/issues/2951)).

### Two Unreal titles were being quietly charged 2 GiB for memory they never got

No picture with this one — neither title renders yet. *Sifu* and *The First Berserker: Khazan* both
die a few seconds into boot with Unreal's own out-of-memory report, and the suspicion was that
prosper's direct-memory pool really had run dry. Half of that turned out to be true in a way nobody
had spotted: every time the guest asked us to place a buffer somewhere we had to refuse, we took the
physical memory for it anyway and then forgot we had it. Khazan does that 4,646 times per boot and
Sifu 31,716 times, so Sifu was losing nearly two gigabytes of the pool to allocations that never
existed. That is now fixed.

The other half is the more useful finding, and it is a negative one: with the leak gone, both titles
still assert — and at that moment prosper's pool still has a 230 MiB block free and has failed no
allocation the guest asked for. So the pool was never what stopped them, and whatever is really
going on is inside Unreal's own allocator. Those thousands of refused mappings are not a loss
either: prosper refuses them precisely because the guest already has memory there, and refusing is
what stops us overwriting it. Details in
[#2908](https://github.com/mattias800/prosper/issues/2908).

### The same captured frame, replayed twice, two different pictures

<p align="center"><img src="assets/screenshots/balan-replay-same-file-menu.webp" alt="BALAN WONDERWORLD - the language-select menu over the red-and-gold theatre backdrop, with the option pills and their text rendered"></p>

<p align="center"><img src="assets/screenshots/balan-replay-same-file-slivers.webp" alt="BALAN WONDERWORLD - the same menu from the same captured frame, but the theatre is gone and most of the option pills and glyphs have collapsed into thin diagonal slivers on white"></p>

Both of those came out of **one captured file**, replayed offline by `gpu_replay` on the same
binary minutes apart, with no game running. That is the defect: some of BALAN's menu draws
intermittently produce no geometry at all, so the panels and letters that should have covered the
screen shrink to slivers or disappear, taking the theatre backdrop with them - and it is the same
fault that leaves several other titles showing a flat white frame. It is now reproducible from a
single draw in about three seconds instead of a two-minute boot, and there is a long list of things
it is not: [#2945](https://github.com/mattias800/prosper/issues/2945).

## 2026-08-22

### New Joe & Mac: Caveman Ninja plays start to finish

<p align="center"><img src="assets/screenshots/joe-mac.webp" alt="New Joe & Mac: Caveman Ninja — gameplay: Joe crouched in a jungle level with palms, pink blossom, a volcano behind and coiled snakes either side, with the name plate, score, health bar and a lives counter reading x3"></p>

<p align="center"><img src="assets/screenshots/joe-mac-menu.webp" alt="New Joe & Mac: Caveman Ninja — the game's menu at 1920x1080"></p>

We play this one through, and have done for a while — it is rung 6 with a reviewed `joe-mac-gameplay`
snapshot guard, and it had somehow never appeared here. Tracker
[#1876](https://github.com/mattias800/prosper/issues/1876).

## 2026-08-22

### BALAN's language menu was never waiting for Cross

<p align="center"><img src="assets/screenshots/balan-wonderworld-prologue.webp" alt="BALAN WONDERWORLD — the opening story cutscene at 3840x2160: Leo and Emma standing in a city park at golden hour, a basketball court with graffiti-covered fencing behind them, children playing, trees and a brick building in the background, and speaker cabinets flanking the frame"></p>

Three titles sat on a screen whose own prompt named a button. Only one really was waiting for it.
BALAN's language menu answers Cross with a modal — *change the language to English?* — that 109
Cross presses never got past; **Down** does, and behind it are the title screen, the main menu, and
this, the opening cutscene — 3070 decoded 4K pictures. Unbound wanted **Square**, the button its
cinematic actually asks for. Trackers [#2882](https://github.com/mattias800/prosper/issues/2882), [#2883](https://github.com/mattias800/prosper/issues/2883),
[#2886](https://github.com/mattias800/prosper/issues/2886).

### The eight titles nobody had ever run

<p align="center"><img src="assets/screenshots/unbound-worlds-apart-title-screen.webp" alt="Unbound: Worlds Apart — the title screen at 3840x2160: the UNBOUND / Worlds Apart wordmark in a pale carved typeface over a dark blue forest, a cloaked figure standing left of a glowing blue portal, with a Cross-button prompt below"></p>

<p align="center"><img src="assets/screenshots/balan-wonderworld-language-select.webp" alt="BALAN WONDERWORLD — the language-select menu at 3840x2160, over the game's theatre artwork, with button glyphs along the bottom"></p>

<p align="center"><img src="assets/screenshots/stray-brightness-calibration.webp" alt="Stray — the 4K brightness-calibration screen, a dim reference image with a slider and the game's own Cross Accept prompt"></p>

<p align="center"><img src="assets/screenshots/little-nightmares-2-tarsier-logo.webp" alt="Little Nightmares II — the Tarsier Studios logo at 3840x2160, part of the boot logo sequence"></p>

Eight tracked titles had never been booted. All eight now have: three reach a menu or title screen,
one a logo sequence, four render nothing. *Unbound* is the best of them — that is its real title
screen, on 9% of frames. The point was the comparison, not the eight runs: what they share is
symptoms, and every rung-0 wall is its own.
[`NEVER_BOOTED_SURVEY_2026_08.md`](prosper/docs/games/NEVER_BOOTED_SURVEY_2026_08.md).

### Sonic Origins reaches its title screen, and the wall was a dialog box

<p align="center"><img src="assets/screenshots/sonic-origins-title-screen.webp" alt="Sonic Origins — the title screen at 3840x2160: the classic winged gold ring emblem with blue stars, Sonic peering over a red-and-white striped banner, in front of the painted South Island seascape with cliffs, clouds and sunlit water"></p>

<p align="center"><img src="assets/screenshots/sonic-origins-autosave-notice.webp" alt="Sonic Origins — the game's own boot notice at 3840x2160: a white panel over the cyan and green striped menu background, a glowing gold ring icon, the text 'This title supports auto save. When this icon is shown, do not turn off the power. Save data may be corrupted.' and a Close button marked with the Cross glyph"></p>

The most-investigated title in this repository, and the last wall was a modal waiting for CROSS.
Nine lanes went at its black startup frame. What finally moved it was tonight's save-data fix — the
guest loops on `cmp eax,0x809f0018` and sleeps, and prosper returned exactly that. Rung 1 to rung 2.
The banner is empty because the wordmark never draws
([#2920](https://github.com/mattias800/prosper/issues/2920)).
### Sonic Origins' SONIC TEAM logo is blue

<p align="center"><img src="assets/screenshots/sonic-origins-sonic-team-logo-blue.webp" alt="Sonic Origins — the SONIC TEAM logo at 3840x2160: the blue Sonic head silhouette and blue SONIC TEAM wordmark on a near-white background"></p>

The 2026-08-20 entry further down this page has the same frame in **purple**, and that was an
honest record of what prosper drew that day: every movie in the title composited with its two chroma
components collapsed onto one, so a gold ring rendered green and anything blue rendered magenta.
[#2731](https://github.com/mattias800/prosper/issues/2731) is fixed, and this is the same logo from
the same route on current master — a direct, unmodified `tools/screenshot` capture, default launch
with no input, sample 14 of a 420 s run at t=150 s. The old entry stays where it is.

Refs [#2904](https://github.com/mattias800/prosper/issues/2904).

### Beast of Reincarnation: the whole game was under a coat of white paint

<p align="center"><img src="assets/screenshots/beast-of-reincarnation-deluxe-bonus-dialog.webp" alt="Beast of Reincarnation — the game's own Digital Deluxe bonus dialog: an item list with Big Dipper, Black Shiba Skin, Special Hat, Amber and crop seedlings, a scrollbar, an orange note and an OK button, rendered at 3840x2160"></p>

<p align="center"><img src="assets/screenshots/beast-of-reincarnation-game-freak-logo.webp" alt="Beast of Reincarnation — the GAME FREAK developer logo in white on black, rendered at 3840x2160"></p>

Game Freak's first PS5 title, and the corpus's second confirmed UE5. A default launch shows a flat
white 4K frame for four minutes, while the guest runs happily and prosper renders hundreds of draw
batches a second. Two causes: a missing SDWA instruction form dropping 404 draws a run, and 8,192
fast-clear-eliminate draws painted as ordinary colour
([#1588](https://github.com/mattias800/prosper/issues/1588)). Under a default-off lever, this is
underneath.
### Gollum's boot was killed by a divide by zero, and the divisor was a channel count nobody wrote

`libSceAudiodec` was entirely unimplemented, so its nine entry points fell to the dispatcher's
`return 0` — which is `SCE_OK`. Unreal's Electra player believed it had an AAC decoder, ran a decode
that wrote nothing, and divided by the channel count nothing had written. Now implemented against the
real ABI, recovered from the title's own call sites. Still rung 0; next blocker
[#2898](https://github.com/mattias800/prosper/issues/2898).
### Hi-Fi RUSH reaches its title screen on the first try

<p align="center"><img src="assets/screenshots/hifi-rush-title.webp" alt="Hi-Fi RUSH title screen — the yellow branding, shattered logo and Press Any Button prompt, rendered at 3840x2160"></p>

<p align="center"><img src="assets/screenshots/hifi-rush-rooftop-black-materials.webp" alt="Hi-Fi RUSH Vandelay rooftop — correct geometry, depth and sky gradient, with every opaque surface shaded flat black"></p>

Added to the library in the evening, at its title screen a few hours later — 281 ms to
`BOOT_COMPLETE`, default launch, no throttle, no pad. The second picture is the Vandelay rooftop,
where geometry, depth and the sky gradient are all correct and every opaque surface is a silhouette,
which narrows the defect nicely.
### Khazan spent four seconds booting and then waited forever for one wrong hexadecimal digit

All 79 threads parked in a syscall, `sceSaveDataGetEventResult` polled 5,020 times in 90 seconds.
The guest's wait loop accepts exactly one value; prosper answered the code meaning *"still in
flight"*, returned when nothing was in flight. Run as a control, *Earthion* turned out to have had
its whole save-data subsystem dead for the same reason.
### PGA TOUR 2K25 told us exactly what was wrong, in English, and it was not what it said

*"PSN is an old version that cannot be used by the current player runtime"* — and nothing was old,
and no module was missing. Unity's PSN native half links into the user-assemblies module, prosper
started it with a null parameter block, and the mismatch branch's own error message read the version
off that null pointer. The error handler was the crash.
### Yakuza Kiwami allocates its entire game heap through a Sony API nobody had implemented

No picture with this one — the title still does not render. The finding is what moved.

*Yakuza Kiwami* (`PPSA31334`) died **0.0 seconds** into every boot, writing to address `0x1d0000`.
That address is the tell: it is far too low to be a real guest pointer, and it is what you get when
an allocator is handed a base address of roughly nothing and starts walking.

The base came from `sceAmprAmmGetVirtualAddressRanges`. AMM is the memory-mapping half of
libSceAmpr — the same command-buffer construct prosper already used for asynchronous **file reads**,
pointed at pages instead of bytes — and this title runs its *whole* game heap through it: it asks
AMM for up to 512 GiB of address space, hands it 10 GiB of physical memory, and then maps 2 MiB
chunks in on demand for the rest of the run. All seven of the AMM entry points it needs fell to
prosper's unimplemented default, which returns 0 and writes nothing.

Returning 0 sounds harmless. It is not, when the guest is reading your *out-parameters*: the
initialiser reaches that call on a path that never zeroes its own struct, so "wrote nothing" meant
the allocator took its virtual-address window from whatever was left on the stack. Everything after
that was the allocator faithfully doing what it was told.

With AMM implemented the boot now reserves a real 68 GiB window, takes its 10 GiB pool, and services
23 map commands before it gets somewhere new — far enough to initialise save data and start loading
assets, where it stops with the game's own message:

```
Failed!! Load Devil2 Shader Archive
Failed!! Load Ptc Shader Archive
```

That is the next wall, and it is a different one: `sceAmprAprCommandBufferReadFileGatherScatter`
([#2872](https://github.com/mattias800/prosper/issues/2872)), the scatter/gather sibling of a file
read prosper already implements. The archives never arrive, so the object is null, so the next
method call dereferences it. Still rung 0 — but the fault moved from the memory allocator to the
asset loader, which is the direction that counts. Tracker
[#2864](https://github.com/mattias800/prosper/issues/2864).

One footnote worth having: this turned out not to be a one-title fix. *Judgment* (`PPSA02739`),
onboarded the same day, imports **all seven** of the same AMM entry points — and both of the follow-up
gaps too, the scatter/gather read and AMM's `Unmap`. Checked by NID against its own import table,
not inferred from the shared publisher.

### Our first CryEngine title deadlocks 81 ms in, on a library it never asked for

No picture this time — the interesting thing about *Sniper Ghost Warrior Contracts 2* (`PPSA03130`)
is that there was nothing to photograph, and *why* there was nothing.

The first boot attempt produced no screenshots, no log past the renderer line, and an empty
manifest. That is a shape worth recognising, because it reads like a defect and is not one: the run
had been killed from outside. `tools/screenshot --timeout` cannot fire during boot — the deadline is
checked inside the sampling loop, and that loop is only reached after `boot_program()` returns.
`boot_program()` ends by running the guest's own module initialisers, so a title can sit inside it
forever with the tool's own limit inoperative.

prosper has recorded seven boot phases for a long time. It turned out **no build the project ships
could print any of them** — the feature was compile-time optional, the default build excluded the
whole folder from `prosper_core`, `enable()` was never called anywhere in the tree, and nothing
subscribed to the event bus. Four independent reasons, any one sufficient. `PROSPER_BOOTPHASE=1` now
prints them, and the answer arrived in one run:

```text
[bootphase] +80.6ms MODULES_MAPPED
[bootphase] +81.0ms STUBS_INSTALLED
[bootphase] +81.1ms GUEST_INITS_RUNNING     <- and BOOT_COMPLETE never comes
```

Not slow, not starved — **stuck**. Over 221 s the process used 0.00 s of CPU and read 0 bytes, with
every thread parked in a futex. `guest_bt` named the frame: the `module_start` of
`sce_module/libSceNpCppWebApi.prx`, a library this title **does not import** (its own NP library is
the unrelated `libSceNpWebApi2`). prosper preloads it because the file exists, under a rule added for
*Sonic Origins*, which really does import it. Remove that one file from the tree and the same binary
reaches `BOOT_COMPLETE` in 70 ms and runs.

So a module preloaded for one title had been silently wedging another, and the fix is to preload it
only when something actually imports it.

Which raised the obvious question a reviewer asked and I had not: *how many titles does that change?*
I had checked two. The answer is a census — across the tracked titles, 42 ship that PRX, 40 keep it, and two
lose it: this title, and **Sonic Frontiers**, which nobody had looked at and which has no snapshot
guard to notice. It appears to be harmless (import resolution is by NID, and not one of the 41,638
NIDs that module exports is imported by anything in Frontiers' link graph) but "appears to be" is the
honest phrasing, and a confirming boot of Frontiers belongs to the lane that owns it. A flag on a
shared list is never a two-title question.

Behind that wall the title is still at rung 0, and honestly so. Unmodified, with the fix in, it
boots in 91 ms, streams its assets, and drives a 4K present loop at ~21 flips a second — while prosper
composites exactly nothing. Every sample is a raw guest scanout: one distinct colour, zero non-black
pixels, `published_frames=0`. Two runs on two different trees agree, so it is not an artifact. The
next wall is that no pass produces a present source at all — an ordinary graphics problem, and a much
better place to be than a deadlock.

One footnote worth keeping, because it nearly became a finding. Mid-run the thing looked *parked*: 1 %
CPU, no disk reads, eighteen threads asleep, and exactly one of them — Wwise's `AK::BankManager` —
blocked on a mutex while everything else waited on conditions. That asymmetry reads like a deadlock
with a culprit's name attached. It wasn't; the run resumed thirty seconds later. The box was 70-90 %
I/O-stalled by an unrelated archive extraction the whole time, and a warm page cache meant the "no
disk reads" number was measuring the wrong thing entirely — the read *syscalls* were climbing fine.
A mutex wait is not proof of a deadlock. The holder may just be slow.

### Sonic Frontiers' black world had two locks on the door, not one

No picture in this one — the world is still black. What changed is that we now know how far away it
is, and the number is smaller than it looked.

The Cyber Space stage reaches gameplay with a running clock, and the world behind the HUD is black
because sixteen of the stage's compute programs never execute. Three of them are the ones that
matter: screen-width passes over the frame the player is supposed to see. Their reject line has
named `image_load_mip` for a while, and the issue tracking it said so: *the* single remaining
blocker.

A reject line cannot say that. The recompiler stops at the **first** instruction it cannot lower and
reports that one; it has no way to tell you what is behind it. So we built a throwaway measurement
build — accept `image_load_mip` at LOD 0, knowingly wrong, never merged, run it where nothing is
submitted — purely to ask "and then what?". And then the same three programs stopped again, all of
them, on `s_getpc_b64`.

That second lock turned out to be a small one. The compiler had put a little constant table straight
into the shader blob and addressed it PC-relatively, which prosper already folds — but only when the
table is read back with an *untyped* load. Frontiers reads it with a typed one,
`tbuffer_load_format_x` at `32_FLOAT`, which is a 32-bit format that converts nothing, so the bytes
it fetches are the bytes that are there. The fold was already correct for it; a guard spelled
"untyped only" was the whole obstacle. That is what this PR fixes.

Two things nearly went wrong on the way, and both are the same shape — a check that looked like a
check. A typed fetch also honours the descriptor's channel routing, which the untyped one ignores,
and this game's table descriptor routes three of its four channels to a constant zero; the first
version of the fix only looked at the format, which would have been right here and silently wrong one
instruction over. And the test written to pin the *second* correction passed under a mutation that
deliberately broke the thing it was pinning — it was asserting "did the program compile", and that
program does not compile for an unrelated reason, so it could never have failed. It asks the detector
directly now.

With both cleared, all three programs vanish from the skipped list — they recompile and they run.
(Only one of the two is fixed here. The other is still open, so this measurement was taken with a
throwaway build that waves the mip instruction through at level zero — deliberately wrong output,
never merged, run where nothing is submitted. It answers "is anything else in the way", and the
answer is no.)

```text
before   [compute-census] 65536 dispatch decisions over 30 program(s)   13 programs listed, all executed=0
after    [compute-census] 65536 dispatch decisions over 30 program(s)   10 programs listed
         gone: 0x2005714000 (3840x135)  0x2005717e00 (3840x405)  0x200571bd00 (3840x270)
```

So the remaining work on those three really is one instruction now, which is what everyone thought
yesterday and was not true yesterday. And we know what it has to read: the guest builds itself a
2048x2048 two-channel float pyramid and binds **thirteen** descriptors to it — one per mip level to
write each one, plus one whole-chain view to read the finished thing back. The levels are sitting in
guest memory the whole time, at offsets prosper already computes correctly for each of those twelve
single-level descriptors. It just has never been able to look at them together.


### The Messenger's title screen runs at 206 fps and 0 fps at the same time

<p align="center"><img src="assets/screenshots/messenger-title-fps-overlay.webp" alt="The Messenger's title screen with a burned-in overlay reading 2.9 FPS (206.3 PRESENTED) 1920X1080"></p>

That counter is burned in by the new `screenshot --fps-overlay`, and both numbers are true. prosper
handed this picture to the display **206 times a second**. Across one 120-second stretch of that run
it published **25,015 frames and exactly one of them differed** from the frame before it. It is a
still image being re-served at full speed.

Nothing is wrong here: it is a title screen, and a title screen is allowed to sit still. The point is
that **a framerate counted from presents cannot tell this apart from a hung game.** That is not
hypothetical — it is how R-Type Delta's regression (#2783) hid for nine days while the guest reached
stage 1 and every presented frame was the same retained one. Any counter we shipped that reported
"206 fps" here would have reported it there too.

So prosper now counts **distinct guest frames** — publications whose pixels actually changed — and
every place a framerate appears shows both, honest number first. `PROGRESS_TRACKER.md` has an FPS
column for it, sourced from a new `FPS record:` line in the game trackers.

### And the first real number: Blue Prince at 4.7 fps

<p align="center"><img src="assets/screenshots/blue-prince-cinematic-fps-overlay.webp" alt="Blue Prince's opening cinematic — a blueprint of Mount Holly — with an overlay reading 4.7 FPS 94% ACTIVE 1920X1080"></p>

The Day One opening cinematic, at native 1080p with no snapshot acceleration, over fifteen minutes.
**4.7 frames per second, and 95% of the run was spent producing them** — that second number is what
says the measurement is honest rather than an average of a fast stretch and a frozen one. The rate
never left the 4.53–4.80 band across all 59 windows. (The overlay in the shot reads 94%, because it
is the running figure at that moment; 95% is where the full run finished.)

This is the "we have work to do" end of the scale, and it is now written down where you can find it
without re-running anything. For comparison the same instrument reads The Messenger's animated
stretches at 15–23 fps.

### Why The Plucky Squire's cutscene never ends

No picture for this one — it is a measurement, and it replaced a guess that had been sitting in the
notes as the frontier.

The record said the route "stops driving input at 525 s", implying the cutscene was waiting for a
button. It is not waiting at all. It advances roughly **300x too slowly to finish**, and two facts
multiply into that:

- the guest's tick rate **collapses 147x** when the 3D world streams in — about 25 polls per second
  in the menus, **0.19** once the level loads;
- in-game time advances **per flip, not per second**. That is deliberate and correct — each flip is
  budgeted one refresh interval — but it means the game clock moves ~16.7 ms per flip however long
  that flip actually took.

At 0.19 flips per second, a 60-second intro needs hours. The 1,200-second run that "never reached
gameplay" had bought a few seconds of it.

It is demonstrated rather than argued: raising only the flip rate walks the guest straight past the
intro to the storybook camera. So the wall is throughput, and the title is CPU-bound in texture
realization — the GPU sits at 5-16% throughout.

### Two more titles reach gameplay — and one reaches it in the dark

**Beneath** (`PPSA27640`) plays. This is the opening dive aboard the science ship: the waypoint
marker counts down as you move, and the characters talk over it. A cutscene would not have a live
distance readout, which is how we know it is the real thing.

<p align="center"><img src="assets/screenshots/beneath-gameplay.webp" alt="Beneath — the opening dive, waypoint HUD reading 21m, dialogue subtitles over a dark seabed"></p>

It is very dark, and that is the game rather than us — but it is worth an eye-check when this one
comes up for manual verification. Getting here needed no renderer work at all; the title was one
input route away. What it *did* need was `PROSPER_NULL_PAGE=1`, and the reason is a nice one: the
game's stack unwinder walks one hop past the end of the frame-pointer chain **on purpose**, because
it stops on a null return address rather than a null frame pointer. We enter the guest with `rbp`
zeroed — which is correct — so that last read lands on address `0x8` and faults. The flag gives the
guest back a low page that reads as zero, which is what the console gave it.

### R-Type Delta, blank for nine days, draws stage 1 again

<p align="center"><img src="assets/screenshots/rtype-delta-stage1-restored.webp" alt="R-Type Delta stage 1: the R-9 and its Force device over a sunset cityscape with enemy formations and the BEAM and score HUD"></p>

The R-9, its Force pod, enemy formations, and a city at sunset. This one is a good story. For nine
days the title rendered its logo and its whole opening movie and then went blank forever — the guest
was fine, reaching stage 1 and writing its save, while prosper published the same retained frame on
every flip.

One shader did that. `sprite_i_vv.ags` is the title's **sprite vertex shader**, so it draws the
menus, the HUD and the gameplay — everything except the logo and the movie, which is exactly the
symptom. The recompiler had been refusing it since a change in August that saved a wave mask in a
register pair and never ended that lifetime; when the shader later reused the same pair for an
ordinary table address, the stale mask made it look like ballot bits and the read was refused.

Reaching it also needed a route, and the title screen taught us something: its prompt is the PS5
**OPTIONS** glyph, not Cross. A Cross-only route sits there forever.

### Sonic Frontiers reaches Cyber Space — and the world is black

<p align="center"><img src="assets/screenshots/sonic-frontiers-cyberspace-hud.webp" alt="Sonic Frontiers Cyber Space — stage clock at 00:55.89, ring counter, star medals and speedometer over an entirely black screen"></p>

Not a pretty picture, and it is here because it is honest. That is a real running stage — the clock
reads 55 seconds, the speedometer needle moves, the music plays — with a hundred streamed terrain
sectors behind a world that never draws. Sixteen of the stage's thirty-two compute programs never
execute.

Three separate recompiler fixes have now unblocked programs on this title and changed **zero
pixels**, so we have stopped assuming the next one will be different. It also prompted a rule
change: reaching gameplay is no longer enough for rung 3, which now asks that the scene actually
render. Frontiers and *Grand Theft Auto V* both sit at rung 2 because of it. Neither regressed —
we just stopped counting a black screen as a win.

## 2026-08-20

### dragon-quest-vii-opening-chapter.png

<p align="center"><img src="assets/screenshots/dragon-quest-vii-opening-chapter.webp" alt="dragon quest vii opening chapter"></p>

feat(dq7): the route reaches the opening chapter in Estard, and Unreal titles get an IoStore package oracle (#2779)

`b166e6de` · [`assets/screenshots/dragon-quest-vii-opening-chapter.webp`](assets/screenshots/dragon-quest-vii-opening-chapter.webp)

### bendy-dark-revival-gameplay.png

<p align="center"><img src="assets/screenshots/bendy-dark-revival-gameplay.webp" alt="bendy dark revival gameplay"></p>

feat(bendy-dark-revival): rung 2 -> rung 3 — a route reaches the PPSA27624 Chapter 1 sections (#2769)

`642fe84b` · [`assets/screenshots/bendy-dark-revival-gameplay.webp`](assets/screenshots/bendy-dark-revival-gameplay.webp)

### tales-graces-f-gameplay-dialogue.png

<p align="center"><img src="assets/screenshots/tales-graces-f-gameplay-dialogue.webp" alt="tales graces f gameplay dialogue"></p>

feat(route): Tales of Graces f Remastered reaches gameplay -- the wall was two OPTIONS-button gates, not the renderer (#2763)

`dd010553` · [`assets/screenshots/tales-graces-f-gameplay-dialogue.webp`](assets/screenshots/tales-graces-f-gameplay-dialogue.webp)

### tales-graces-f-gameplay.png

<p align="center"><img src="assets/screenshots/tales-graces-f-gameplay.webp" alt="tales graces f gameplay"></p>

feat(route): Tales of Graces f Remastered reaches gameplay -- the wall was two OPTIONS-button gates, not the renderer (#2763)

`dd010553` · [`assets/screenshots/tales-graces-f-gameplay.webp`](assets/screenshots/tales-graces-f-gameplay.webp)

### sonic-origins-sonic-team-logo.png

<p align="center"><img src="assets/screenshots/sonic-origins-sonic-team-logo.webp" alt="sonic origins sonic team logo"></p>

docs(compat): refresh the checked-in visual evidence, and repair two trackers that deny screenshots already on master (#2737)

`8c233eb6` · [`assets/screenshots/sonic-origins-sonic-team-logo.webp`](assets/screenshots/sonic-origins-sonic-team-logo.webp)

### tales-graces-f-title-no-input.png

<p align="center"><img src="assets/screenshots/tales-graces-f-title-no-input.webp" alt="tales graces f title no input"></p>

docs(compat): refresh the checked-in visual evidence, and repair two trackers that deny screenshots already on master (#2737)

`8c233eb6` · [`assets/screenshots/tales-graces-f-title-no-input.webp`](assets/screenshots/tales-graces-f-title-no-input.webp)

### issue-2731-tales-graces-f-movie-chroma.png

<p align="center"><img src="prosper/docs/screenshots/issue-2731-tales-graces-f-movie-chroma.webp" alt="issue 2731 tales graces f movie chroma"></p>

docs(compat): refresh the checked-in visual evidence, and repair two trackers that deny screenshots already on master (#2737)

`8c233eb6` · [`prosper/docs/screenshots/issue-2731-tales-graces-f-movie-chroma.webp`](prosper/docs/screenshots/issue-2731-tales-graces-f-movie-chroma.webp)

### issue-2734-little-nightmares-3-corrupt-save-modal.png

<p align="center"><img src="prosper/docs/screenshots/issue-2734-little-nightmares-3-corrupt-save-modal.webp" alt="issue 2734 little nightmares 3 corrupt save modal"></p>

docs(compat): refresh the checked-in visual evidence, and repair two trackers that deny screenshots already on master (#2737)

`8c233eb6` · [`prosper/docs/screenshots/issue-2734-little-nightmares-3-corrupt-save-modal.webp`](prosper/docs/screenshots/issue-2734-little-nightmares-3-corrupt-save-modal.webp)

### asterix-babylon-gameplay.png

<p align="center"><img src="assets/screenshots/asterix-babylon-gameplay.webp" alt="asterix babylon gameplay"></p>

bringup(asterix-babylon): a Triangle-aware input route reaches GAMEPLAY (rung 2 -> 3) (#2736)

`65ebd16c` · [`assets/screenshots/asterix-babylon-gameplay.webp`](assets/screenshots/asterix-babylon-gameplay.webp)

## 2026-08-19

### plucky-squire-chapter1-intro.png

<p align="center"><img src="assets/screenshots/plucky-squire-chapter1-intro.webp" alt="plucky squire chapter1 intro"></p>

docs(plucky): status doc — the chapter-one world renders, plus five falsified hypotheses (#2742)

`b21bf552` · [`assets/screenshots/plucky-squire-chapter1-intro.webp`](assets/screenshots/plucky-squire-chapter1-intro.webp)

## 2026-08-08

### sonic-crossworlds-title.png

<p align="center"><img src="assets/screenshots/sonic-crossworlds-title.webp" alt="sonic crossworlds title"></p>

docs(crossworlds): rung 2 — the title screen renders completely, reproduced across two runs (#2360)

`5166cdb4` · [`assets/screenshots/sonic-crossworlds-title.webp`](assets/screenshots/sonic-crossworlds-title.webp)

## 2026-08-07

### arcrunner-title-screen-default-route.png

<p align="center"><img src="assets/screenshots/arcrunner-title-screen-default-route.webp" alt="arcrunner title screen default route"></p>

ArcRunner: the per-fold account — the guest's builder is released mid-fold, and the contract that forbids it is version-gated off (#2219)

`c42b89c3` · [`assets/screenshots/arcrunner-title-screen-default-route.webp`](assets/screenshots/arcrunner-title-screen-default-route.webp)

## 2026-08-06

### sonic-frontiers-autosave-notice.png

<p align="center"><img src="assets/screenshots/sonic-frontiers-autosave-notice.webp" alt="sonic frontiers autosave notice"></p>

fix(hle): sceSaveDataTransferringMountPs4 must report "no PS4 save", not SCE_OK — Sonic Frontiers reaches its title screen (#2208)

`0be16d5f` · [`assets/screenshots/sonic-frontiers-autosave-notice.webp`](assets/screenshots/sonic-frontiers-autosave-notice.webp)

### sonic-frontiers-main-menu.png

<p align="center"><img src="assets/screenshots/sonic-frontiers-main-menu.webp" alt="sonic frontiers main menu"></p>

fix(hle): sceSaveDataTransferringMountPs4 must report "no PS4 save", not SCE_OK — Sonic Frontiers reaches its title screen (#2208)

`0be16d5f` · [`assets/screenshots/sonic-frontiers-main-menu.webp`](assets/screenshots/sonic-frontiers-main-menu.webp)

### sonic-frontiers-title-screen.png

<p align="center"><img src="assets/screenshots/sonic-frontiers-title-screen.webp" alt="sonic frontiers title screen"></p>

fix(hle): sceSaveDataTransferringMountPs4 must report "no PS4 save", not SCE_OK — Sonic Frontiers reaches its title screen (#2208)

`0be16d5f` · [`assets/screenshots/sonic-frontiers-title-screen.webp`](assets/screenshots/sonic-frontiers-title-screen.webp)

### arcrunner-title-screen.png

<p align="center"><img src="assets/screenshots/arcrunner-title-screen.webp" alt="arcrunner title screen"></p>

docs(arcrunner): the title screen is behind the movie, and the throttle rescues by DELAY not by lock hold (#2205)

`15e22519` · [`assets/screenshots/arcrunner-title-screen.webp`](assets/screenshots/arcrunner-title-screen.webp)

### sonic-origins-sega-logo.png

<p align="center"><img src="assets/screenshots/sonic-origins-sega-logo.webp" alt="sonic origins sega logo"></p>

fix(savedata): sceSaveDataCreateTransactionResource must return a positive resource id (#2121)

`726aa8da` · [`assets/screenshots/sonic-origins-sega-logo.webp`](assets/screenshots/sonic-origins-sega-logo.webp)

### arcrunner-default-route-logos.png

<p align="center"><img src="assets/screenshots/arcrunner-default-route-logos.webp" alt="arcrunner default route logos"></p>

ArcRunner: the init-side generation census — the #1756 question answered, four falsifications, and real graphics off the throttle (#1226) (#2122)

`bc063d75` · [`assets/screenshots/arcrunner-default-route-logos.webp`](assets/screenshots/arcrunner-default-route-logos.webp)

### arcrunner-intro-city.png

<p align="center"><img src="assets/screenshots/arcrunner-intro-city.webp" alt="arcrunner intro city"></p>

ArcRunner renders its intro cinematic — the #1226 fault is a submit-timing race (follow-up to #2077) (#2086)

`3b47dedf` · [`assets/screenshots/arcrunner-intro-city.webp`](assets/screenshots/arcrunner-intro-city.webp)

### arcrunner-intro-space-station.png

<p align="center"><img src="assets/screenshots/arcrunner-intro-space-station.webp" alt="arcrunner intro space station"></p>

ArcRunner renders its intro cinematic — the #1226 fault is a submit-timing race (follow-up to #2077) (#2086)

`3b47dedf` · [`assets/screenshots/arcrunner-intro-space-station.webp`](assets/screenshots/arcrunner-intro-space-station.webp)

### rtype-delta-force-select.png

<p align="center"><img src="assets/screenshots/rtype-delta-force-select.webp" alt="rtype delta force select"></p>

fix(gpu): a saved-EXEC wave mask must survive the NGG fetch-index fold — R-Type Delta reaches its title screen (#2061)

`7cc74ef5` · [`assets/screenshots/rtype-delta-force-select.webp`](assets/screenshots/rtype-delta-force-select.webp)

### rtype-delta-title.png

<p align="center"><img src="assets/screenshots/rtype-delta-title.webp" alt="rtype delta title"></p>

fix(gpu): a saved-EXEC wave mask must survive the NGG fetch-index fold — R-Type Delta reaches its title screen (#2061)

`7cc74ef5` · [`assets/screenshots/rtype-delta-title.webp`](assets/screenshots/rtype-delta-title.webp)

### crisis-core-main-menu.png

<p align="center"><img src="assets/screenshots/crisis-core-main-menu.webp" alt="crisis core main menu"></p>

Crisis Core (PPSA07809) reaches rung 2 — and its #1945 fault is a race the guest wins, not a late write (#2060)

`6ff91efa` · [`assets/screenshots/crisis-core-main-menu.webp`](assets/screenshots/crisis-core-main-menu.webp)

### crisis-core-title.png

<p align="center"><img src="assets/screenshots/crisis-core-title.webp" alt="crisis core title"></p>

Crisis Core (PPSA07809) reaches rung 2 — and its #1945 fault is a race the guest wins, not a late write (#2060)

`6ff91efa` · [`assets/screenshots/crisis-core-title.webp`](assets/screenshots/crisis-core-title.webp)

### crisis-core-voice-language.png

<p align="center"><img src="assets/screenshots/crisis-core-voice-language.webp" alt="crisis core voice language"></p>

Crisis Core (PPSA07809) reaches rung 2 — and its #1945 fault is a race the guest wins, not a late write (#2060)

`6ff91efa` · [`assets/screenshots/crisis-core-voice-language.webp`](assets/screenshots/crisis-core-voice-language.webp)

### sonic-frontiers-middleware-credits.png

<p align="center"><img src="assets/screenshots/sonic-frontiers-middleware-credits.webp" alt="sonic frontiers middleware credits"></p>

fix(present): publish the flipped VideoOut buffer when no pass ever targets it — with a real guest-authorship test and the composited-frame gate intact (#2068)

`fe554cc8` · [`assets/screenshots/sonic-frontiers-middleware-credits.webp`](assets/screenshots/sonic-frontiers-middleware-credits.webp)

### sonic-frontiers-sega-logo.png

<p align="center"><img src="assets/screenshots/sonic-frontiers-sega-logo.webp" alt="sonic frontiers sega logo"></p>

fix(present): publish the flipped VideoOut buffer when no pass ever targets it — with a real guest-authorship test and the composited-frame gate intact (#2068)

`fe554cc8` · [`assets/screenshots/sonic-frontiers-sega-logo.webp`](assets/screenshots/sonic-frontiers-sega-logo.webp)

### rtype-delta-opening-movie-colour.png

<p align="center"><img src="assets/screenshots/rtype-delta-opening-movie-colour.webp" alt="rtype delta opening movie colour"></p>

fix(gpu): recognise an AvPlayer chroma plane declared as a one-layer 2D array (#2037)

`7569a81c` · [`assets/screenshots/rtype-delta-opening-movie-colour.webp`](assets/screenshots/rtype-delta-opening-movie-colour.webp)

### issue-1946-health-warning-before-after.png

<p align="center"><img src="prosper/docs/screenshots/issue-1946-health-warning-before-after.webp" alt="issue 1946 health warning before after"></p>

fix(agc): offer the render-target-0 blend key on every SDK version — The Oregon Trail's whole UI layer was unblended (#1946) (#2031)

`c76504b4` · [`prosper/docs/screenshots/issue-1946-health-warning-before-after.webp`](prosper/docs/screenshots/issue-1946-health-warning-before-after.webp)

### issue-1946-slate-blend-before-after.png

<p align="center"><img src="prosper/docs/screenshots/issue-1946-slate-blend-before-after.webp" alt="issue 1946 slate blend before after"></p>

fix(agc): offer the render-target-0 blend key on every SDK version — The Oregon Trail's whole UI layer was unblended (#1946) (#2031)

`c76504b4` · [`prosper/docs/screenshots/issue-1946-slate-blend-before-after.webp`](prosper/docs/screenshots/issue-1946-slate-blend-before-after.webp)

### sonic-crossworlds-sega-logo.png

<p align="center"><img src="assets/screenshots/sonic-crossworlds-sega-logo.webp" alt="sonic crossworlds sega logo"></p>

docs(crossworlds): Sonic Racing: CrossWorlds reaches rung 1 — the SEGA logo renders (#2039)

`99a98232` · [`assets/screenshots/sonic-crossworlds-sega-logo.webp`](assets/screenshots/sonic-crossworlds-sega-logo.webp)

### little-nightmares-3-eula.png

<p align="center"><img src="assets/screenshots/little-nightmares-3-eula.webp" alt="little nightmares 3 eula"></p>

docs(little-nightmares-3): #2014 is a wrong background clear, not a channel map — plus the first input route (#2041)

`8e7061f0` · [`assets/screenshots/little-nightmares-3-eula.webp`](assets/screenshots/little-nightmares-3-eula.webp)

## 2026-08-05

### little-nightmares-3-title-screen.png

<p align="center"><img src="assets/screenshots/little-nightmares-3-title-screen.webp" alt="little nightmares 3 title screen"></p>

docs(little-nightmares-3): rung 2 — the title screen renders; land the ruled-out record (#2017)

`dafc7d0f` · [`assets/screenshots/little-nightmares-3-title-screen.webp`](assets/screenshots/little-nightmares-3-title-screen.webp)

### rtype-delta-rung1-logo-and-opening-movie.png

<p align="center"><img src="assets/screenshots/rtype-delta-rung1-logo-and-opening-movie.webp" alt="rtype delta rung1 logo and opening movie"></p>

docs(rtype): R-Type Delta reaches rung 1 — the #1746 startup race is host CPU speed, not a prosper defect (#2009)

`91bd49ce` · [`assets/screenshots/rtype-delta-rung1-logo-and-opening-movie.webp`](assets/screenshots/rtype-delta-rung1-logo-and-opening-movie.webp)

### oregon-trail-title-screen.png

<p align="center"><img src="assets/screenshots/oregon-trail-title-screen.webp" alt="oregon trail title screen"></p>

diag(fault): probe every guest-pointer register at a worker fault, not just rdx/rax (#1992)

`c292b920` · [`assets/screenshots/oregon-trail-title-screen.webp`](assets/screenshots/oregon-trail-title-screen.webp)

### oregon-trail-gameloft-splash.png

<p align="center"><img src="assets/screenshots/oregon-trail-gameloft-splash.webp" alt="oregon trail gameloft splash"></p>

fix(hle): scePthread* must return libkernel-encoded errors — Oregon Trail advances three checkpoints (#1984)

`9710c4e5` · [`assets/screenshots/oregon-trail-gameloft-splash.webp`](assets/screenshots/oregon-trail-gameloft-splash.webp)

### oregon-trail-health-warning.png

<p align="center"><img src="assets/screenshots/oregon-trail-health-warning.webp" alt="oregon trail health warning"></p>

fix(hle): scePthread* must return libkernel-encoded errors — Oregon Trail advances three checkpoints (#1984)

`9710c4e5` · [`assets/screenshots/oregon-trail-health-warning.webp`](assets/screenshots/oregon-trail-health-warning.webp)

### bendy-dark-revival-title.png

<p align="center"><img src="assets/screenshots/bendy-dark-revival-title.webp" alt="bendy dark revival title"></p>

fix(avplayer): end a source nobody consumes on its own media clock (#1981)

`b7cb661c` · [`assets/screenshots/bendy-dark-revival-title.webp`](assets/screenshots/bendy-dark-revival-title.webp)

### asterix-babylon-intro-cutscene.png

<p align="center"><img src="assets/screenshots/asterix-babylon-intro-cutscene.webp" alt="asterix babylon intro cutscene"></p>

feat(avplayer): implement sceAvPlayerJumpToTime and honour the guest file-replacement reader (#1974)

`ea299e97` · [`assets/screenshots/asterix-babylon-intro-cutscene.webp`](assets/screenshots/asterix-babylon-intro-cutscene.webp)

### asterix-babylon-title.png

<p align="center"><img src="assets/screenshots/asterix-babylon-title.webp" alt="asterix babylon title"></p>

feat(avplayer): implement sceAvPlayerJumpToTime and honour the guest file-replacement reader (#1974)

`ea299e97` · [`assets/screenshots/asterix-babylon-title.webp`](assets/screenshots/asterix-babylon-title.webp)

### little-nightmares-3-boot-splash.png

<p align="center"><img src="assets/screenshots/little-nightmares-3-boot-splash.webp" alt="little nightmares 3 boot splash"></p>

fix(ajm): accept the config revision — Little Nightmares III reaches rung 1 (#1966)

`8a21470f` · [`assets/screenshots/little-nightmares-3-boot-splash.webp`](assets/screenshots/little-nightmares-3-boot-splash.webp)

### sonic-frontiers-opening-sequence.png

<p align="center"><img src="assets/screenshots/sonic-frontiers-opening-sequence.webp" alt="sonic frontiers opening sequence"></p>

docs(sonic-frontiers): rung 1 — it renders; the rung-0 reading was a failure-only diagnostic (#1969)

`56c6a3d7` · [`assets/screenshots/sonic-frontiers-opening-sequence.webp`](assets/screenshots/sonic-frontiers-opening-sequence.webp)

### sonic-frontiers-sonic-team-logo.png

<p align="center"><img src="assets/screenshots/sonic-frontiers-sonic-team-logo.webp" alt="sonic frontiers sonic team logo"></p>

docs(sonic-frontiers): rung 1 — it renders; the rung-0 reading was a failure-only diagnostic (#1969)

`56c6a3d7` · [`assets/screenshots/sonic-frontiers-sonic-team-logo.webp`](assets/screenshots/sonic-frontiers-sonic-team-logo.webp)

## 2026-08-04

### oregon-trail-legal-popup.png

<p align="center"><img src="assets/screenshots/oregon-trail-legal-popup.webp" alt="oregon trail legal popup"></p>

feat(oregon): reach rung 1 — the startup legal popup renders on a default launch (#1950)

`1f510121` · [`assets/screenshots/oregon-trail-legal-popup.webp`](assets/screenshots/oregon-trail-legal-popup.webp)

### beneath-title.png

<p align="center"><img src="assets/screenshots/beneath-title.webp" alt="beneath title"></p>

docs: record Beneath title screen

`a2034338` · [`assets/screenshots/beneath-title.webp`](assets/screenshots/beneath-title.webp)

### forgotten-city-title.png

<p align="center"><img src="assets/screenshots/forgotten-city-title.webp" alt="forgotten city title"></p>

docs: record first-run compatibility baselines

`95ee2215` · [`assets/screenshots/forgotten-city-title.webp`](assets/screenshots/forgotten-city-title.webp)

### tactics-ogre-hevc-movie.png

<p align="center"><img src="assets/screenshots/tactics-ogre-hevc-movie.webp" alt="tactics ogre hevc movie"></p>

docs(tactics-ogre): record restored HEVC presentation

`fa6c95dc` · [`assets/screenshots/tactics-ogre-hevc-movie.webp`](assets/screenshots/tactics-ogre-hevc-movie.webp)

### tactics-ogre-reborn-gameplay.png

<p align="center"><img src="assets/screenshots/tactics-ogre-reborn-gameplay.webp" alt="tactics ogre reborn gameplay"></p>

Document Tactics Ogre tutorial battle

`2d1913ad` · [`assets/screenshots/tactics-ogre-reborn-gameplay.webp`](assets/screenshots/tactics-ogre-reborn-gameplay.webp)

## 2026-08-03

### tactics-ogre-reborn-opening-scene.png

<p align="center"><img src="assets/screenshots/tactics-ogre-reborn-opening-scene.webp" alt="tactics ogre reborn opening scene"></p>

Document Tactics Ogre opening scene

`b3cca048` · [`assets/screenshots/tactics-ogre-reborn-opening-scene.webp`](assets/screenshots/tactics-ogre-reborn-opening-scene.webp)

### house-of-the-dead-2-remake-gameplay.png

<p align="center"><img src="assets/screenshots/house-of-the-dead-2-remake-gameplay.webp" alt="house of the dead 2 remake gameplay"></p>

Document House of the Dead 2 gameplay

`f977e012` · [`assets/screenshots/house-of-the-dead-2-remake-gameplay.webp`](assets/screenshots/house-of-the-dead-2-remake-gameplay.webp)

### tactics-ogre-title.png

<p align="center"><img src="assets/screenshots/tactics-ogre-title.webp" alt="tactics ogre title"></p>

Add Tactics Ogre title milestone

`da52181f` · [`assets/screenshots/tactics-ogre-title.webp`](assets/screenshots/tactics-ogre-title.webp)

### house-of-the-dead-2-remake-title.png

<p align="center"><img src="assets/screenshots/house-of-the-dead-2-remake-title.webp" alt="house of the dead 2 remake title"></p>

Document newly tested game compatibility

`a1aff2e9` · [`assets/screenshots/house-of-the-dead-2-remake-title.webp`](assets/screenshots/house-of-the-dead-2-remake-title.webp)

### rtype-delta-movie-coordinate-progress.png

<p align="center"><img src="assets/screenshots/rtype-delta-movie-coordinate-progress.webp" alt="rtype delta movie coordinate progress"></p>

fix(gpu): honor unnormalized sample coordinates

`941da33c` · [`assets/screenshots/rtype-delta-movie-coordinate-progress.webp`](assets/screenshots/rtype-delta-movie-coordinate-progress.webp)

### blue-prince-hall.png

<p align="center"><img src="assets/screenshots/blue-prince-hall.webp" alt="blue prince hall"></p>

Fix Blue Prince hall snapshot guard (#1813)

`bf861656` · [`assets/screenshots/blue-prince-hall.webp`](assets/screenshots/blue-prince-hall.webp)

## 2026-08-02

### earthion-title-menu.png

<p align="center"><img src="assets/screenshots/earthion-title-menu.webp" alt="earthion title menu"></p>

feat(earthion): route past the intro — the "missing picture" was a black text page (#1590) (#1775)

`8b1f6254` · [`assets/screenshots/earthion-title-menu.webp`](assets/screenshots/earthion-title-menu.webp)

### tales-graces-f-options.png

<p align="center"><img src="assets/screenshots/tales-graces-f-options.webp" alt="tales graces f options"></p>

feat(talesgraces): routes to the title screen and the new-game Options screen (PPSA19991 rung 2) (#1759)

`e50594cc` · [`assets/screenshots/tales-graces-f-options.webp`](assets/screenshots/tales-graces-f-options.webp)

### tales-graces-f-title.png

<p align="center"><img src="assets/screenshots/tales-graces-f-title.webp" alt="tales graces f title"></p>

feat(talesgraces): routes to the title screen and the new-game Options screen (PPSA19991 rung 2) (#1759)

`e50594cc` · [`assets/screenshots/tales-graces-f-title.webp`](assets/screenshots/tales-graces-f-title.webp)

### bendy-gameplay.png

<p align="center"><img src="assets/screenshots/bendy-gameplay.webp" alt="bendy gameplay"></p>

docs(compat): boot sweep of fourteen titles on c79f742e — corrected rungs, four new rows, and a frame-rate census (#1740)

`673aacb1` · [`assets/screenshots/bendy-gameplay.webp`](assets/screenshots/bendy-gameplay.webp)

### bendy-title.png

<p align="center"><img src="assets/screenshots/bendy-title.webp" alt="bendy title"></p>

docs(compat): boot sweep of fourteen titles on c79f742e — corrected rungs, four new rows, and a frame-rate census (#1740)

`673aacb1` · [`assets/screenshots/bendy-title.webp`](assets/screenshots/bendy-title.webp)

### pathless-title.png

<p align="center"><img src="assets/screenshots/pathless-title.webp" alt="pathless title"></p>

docs(compat): boot sweep of fourteen titles on c79f742e — corrected rungs, four new rows, and a frame-rate census (#1740)

`673aacb1` · [`assets/screenshots/pathless-title.webp`](assets/screenshots/pathless-title.webp)

### plucky-squire-title.png

<p align="center"><img src="assets/screenshots/plucky-squire-title.webp" alt="plucky squire title"></p>

docs(compat): boot sweep of fourteen titles on c79f742e — corrected rungs, four new rows, and a frame-rate census (#1740)

`673aacb1` · [`assets/screenshots/plucky-squire-title.webp`](assets/screenshots/plucky-squire-title.webp)

### astro-bot-opening-cinematic.png

<p align="center"><img src="assets/screenshots/astro-bot-opening-cinematic.webp" alt="astro bot opening cinematic"></p>

docs(astro): Astro Bot enters COMPATIBILITY.md at rung 2 — the title screen renders (#1736)

`a1f3b05c` · [`assets/screenshots/astro-bot-opening-cinematic.webp`](assets/screenshots/astro-bot-opening-cinematic.webp)

### astro-bot-title.png

<p align="center"><img src="assets/screenshots/astro-bot-title.webp" alt="astro bot title"></p>

docs(astro): Astro Bot enters COMPATIBILITY.md at rung 2 — the title screen renders (#1736)

`a1f3b05c` · [`assets/screenshots/astro-bot-title.webp`](assets/screenshots/astro-bot-title.webp)

### astro-bot-worldmap-background.png

<p align="center"><img src="assets/screenshots/astro-bot-worldmap-background.webp" alt="astro bot worldmap background"></p>

fix(gpu): CB_COLOR_CONTROL.MODE must not override the guest's colour write mask (#1728)

`58abbc7d` · [`assets/screenshots/astro-bot-worldmap-background.webp`](assets/screenshots/astro-bot-worldmap-background.webp)

## 2026-08-01

### tales-graces-f-criware.png

<p align="center"><img src="assets/screenshots/tales-graces-f-criware.webp" alt="tales graces f criware"></p>

fix(hle): deliver the APR completion event for a zero-tag binding (#1666) (#1667)

`f1c716e8` · [`assets/screenshots/tales-graces-f-criware.webp`](assets/screenshots/tales-graces-f-criware.webp)

### tales-graces-f-publisher.png

<p align="center"><img src="assets/screenshots/tales-graces-f-publisher.webp" alt="tales graces f publisher"></p>

fix(hle): deliver the APR completion event for a zero-tag binding (#1666) (#1667)

`f1c716e8` · [`assets/screenshots/tales-graces-f-publisher.webp`](assets/screenshots/tales-graces-f-publisher.webp)

### issue-1630-grid-after.png

<p align="center"><img src="prosper/docs/screenshots/issue-1630-grid-after.webp" alt="issue 1630 grid after"></p>

feat(app): per-title background art and focus music in the library (#1647)

`0553c329` · [`prosper/docs/screenshots/issue-1630-grid-after.webp`](prosper/docs/screenshots/issue-1630-grid-after.webp)

### issue-1630-grid-before.png

<p align="center"><img src="prosper/docs/screenshots/issue-1630-grid-before.webp" alt="issue 1630 grid before"></p>

feat(app): per-title background art and focus music in the library (#1647)

`0553c329` · [`prosper/docs/screenshots/issue-1630-grid-before.webp`](prosper/docs/screenshots/issue-1630-grid-before.webp)

### issue-1630-library-background-1.png

<p align="center"><img src="prosper/docs/screenshots/issue-1630-library-background-1.webp" alt="issue 1630 library background 1"></p>

feat(app): per-title background art and focus music in the library (#1647)

`0553c329` · [`prosper/docs/screenshots/issue-1630-library-background-1.webp`](prosper/docs/screenshots/issue-1630-library-background-1.webp)

### issue-1630-library-background-2.png

<p align="center"><img src="prosper/docs/screenshots/issue-1630-library-background-2.webp" alt="issue 1630 library background 2"></p>

feat(app): per-title background art and focus music in the library (#1647)

`0553c329` · [`prosper/docs/screenshots/issue-1630-library-background-2.webp`](prosper/docs/screenshots/issue-1630-library-background-2.webp)

### issue-1630-library-background-3.png

<p align="center"><img src="prosper/docs/screenshots/issue-1630-library-background-3.webp" alt="issue 1630 library background 3"></p>

feat(app): per-title background art and focus music in the library (#1647)

`0553c329` · [`prosper/docs/screenshots/issue-1630-library-background-3.webp`](prosper/docs/screenshots/issue-1630-library-background-3.webp)

### syberia-gameplay.png

<p align="center"><img src="assets/screenshots/syberia-gameplay.webp" alt="syberia gameplay"></p>

docs(syberia): validated route to gameplay, and localize the black scene to one format gap (#1622)

`757d29a3` · [`assets/screenshots/syberia-gameplay.webp`](assets/screenshots/syberia-gameplay.webp)

### syberia-title.png

<p align="center"><img src="assets/screenshots/syberia-title.webp" alt="syberia title"></p>

docs(syberia): validated route to gameplay, and localize the black scene to one format gap (#1622)

`757d29a3` · [`assets/screenshots/syberia-title.webp`](assets/screenshots/syberia-title.webp)

### worms-armageddon-gameplay.png

<p align="center"><img src="assets/screenshots/worms-armageddon-gameplay.webp" alt="worms armageddon gameplay"></p>

fix(pad): scePadGetHandle looks up an open handle instead of fabricating one (#1623)

`45024ab2` · [`assets/screenshots/worms-armageddon-gameplay.webp`](assets/screenshots/worms-armageddon-gameplay.webp)

## 2026-07-31

### syberia-profile.png

<p align="center"><img src="assets/screenshots/syberia-profile.webp" alt="syberia profile"></p>

fix(agc): register sceAgcAcbWriteData — Syberia goes from hard hang to its profile menu (#1610)

`0502aaf1` · [`assets/screenshots/syberia-profile.webp`](assets/screenshots/syberia-profile.webp)

### nikoderiko-title.png

<p align="center"><img src="assets/screenshots/nikoderiko-title.webp" alt="nikoderiko title"></p>

docs(compat): add Nikoderiko at title screen and The Oregon Trail at research tier (#1608)

`408201a4` · [`assets/screenshots/nikoderiko-title.webp`](assets/screenshots/nikoderiko-title.webp)

### greak-title.png

<p align="center"><img src="assets/screenshots/greak-title.webp" alt="greak title"></p>

feat(recompiler): lower s_ttracedata — Greak and Rugrats reach gameplay (#1600)

`68259cee` · [`assets/screenshots/greak-title.webp`](assets/screenshots/greak-title.webp)

### greak.png

<p align="center"><img src="assets/screenshots/greak.webp" alt="greak"></p>

feat(recompiler): lower s_ttracedata — Greak and Rugrats reach gameplay (#1600)

`68259cee` · [`assets/screenshots/greak.webp`](assets/screenshots/greak.webp)

### rugrats-title.png

<p align="center"><img src="assets/screenshots/rugrats-title.webp" alt="rugrats title"></p>

feat(recompiler): lower s_ttracedata — Greak and Rugrats reach gameplay (#1600)

`68259cee` · [`assets/screenshots/rugrats-title.webp`](assets/screenshots/rugrats-title.webp)

### rugrats.png

<p align="center"><img src="assets/screenshots/rugrats.webp" alt="rugrats"></p>

feat(recompiler): lower s_ttracedata — Greak and Rugrats reach gameplay (#1600)

`68259cee` · [`assets/screenshots/rugrats.webp`](assets/screenshots/rugrats.webp)

### asterix-slap-them-all.png

<p align="center"><img src="assets/screenshots/asterix-slap-them-all.webp" alt="asterix slap them all"></p>

docs(compat): add Asterix Slap Them All and Summer Sports Games at gameplay (#1604)

`8f6095a8` · [`assets/screenshots/asterix-slap-them-all.webp`](assets/screenshots/asterix-slap-them-all.webp)

### summer-sports-games.png

<p align="center"><img src="assets/screenshots/summer-sports-games.webp" alt="summer sports games"></p>

docs(compat): add Asterix Slap Them All and Summer Sports Games at gameplay (#1604)

`8f6095a8` · [`assets/screenshots/summer-sports-games.webp`](assets/screenshots/summer-sports-games.webp)

### joe-mac-menu.png

<p align="center"><img src="assets/screenshots/joe-mac-menu.webp" alt="joe mac menu"></p>

docs(compat): record five newly triaged titles, two of them rendering (#1596)

`46bf1a27` · [`assets/screenshots/joe-mac-menu.webp`](assets/screenshots/joe-mac-menu.webp)

### joe-mac.png

<p align="center"><img src="assets/screenshots/joe-mac.webp" alt="joe mac"></p>

docs(compat): record five newly triaged titles, two of them rendering (#1596)

`46bf1a27` · [`assets/screenshots/joe-mac.webp`](assets/screenshots/joe-mac.webp)

### worms-armageddon-title.png

<p align="center"><img src="assets/screenshots/worms-armageddon-title.webp" alt="worms armageddon title"></p>

docs(compat): record five newly triaged titles, two of them rendering (#1596)

`46bf1a27` · [`assets/screenshots/worms-armageddon-title.webp`](assets/screenshots/worms-armageddon-title.webp)

### alex-kidd.png

<p align="center"><img src="assets/screenshots/alex-kidd.webp" alt="alex kidd"></p>

test(snapshot): reviewed alexkidd-gameplay content guard — PPSA02664 reaches ladder rung 6 (#1582)

`44a08fa5` · [`assets/screenshots/alex-kidd.webp`](assets/screenshots/alex-kidd.webp)

### dragon-quest-vii-onboarding.png

<p align="center"><img src="assets/screenshots/dragon-quest-vii-onboarding.webp" alt="dragon quest vii onboarding"></p>

docs: record Dragon Quest VII onboarding

`ae95a013` · [`assets/screenshots/dragon-quest-vii-onboarding.webp`](assets/screenshots/dragon-quest-vii-onboarding.webp)

### dragon-quest-vii-name-confirmation.png

<p align="center"><img src="assets/screenshots/dragon-quest-vii-name-confirmation.webp" alt="dragon quest vii name confirmation"></p>

Document DQ7 name confirmation milestone

`e02961e2` · [`assets/screenshots/dragon-quest-vii-name-confirmation.webp`](assets/screenshots/dragon-quest-vii-name-confirmation.webp)

### dragon-quest-vii-name-entry.png

<p align="center"><img src="assets/screenshots/dragon-quest-vii-name-entry.webp" alt="dragon quest vii name entry"></p>

Document Dragon Quest name entry

`1a6ef445` · [`assets/screenshots/dragon-quest-vii-name-entry.webp`](assets/screenshots/dragon-quest-vii-name-entry.webp)

### space-adventure-cobra.png

<p align="center"><img src="assets/screenshots/space-adventure-cobra.webp" alt="space adventure cobra"></p>

fix(runtime): preserve guest TLS across write-watch faults

`ce09bf50` · [`assets/screenshots/space-adventure-cobra.webp`](assets/screenshots/space-adventure-cobra.webp)

### gris.png

<p align="center"><img src="assets/screenshots/gris.webp" alt="gris"></p>

docs: record GRIS opening gameplay

`4424ba00` · [`assets/screenshots/gris.webp`](assets/screenshots/gris.webp)

### issue-1459-astrobot-blue-fmv-gpu-present.png

<p align="center"><img src="prosper/docs/screenshots/issue-1459-astrobot-blue-fmv-gpu-present.webp" alt="issue 1459 astrobot blue fmv gpu present"></p>

docs: capture Astro Bot blue intro

`264c70c2` · [`prosper/docs/screenshots/issue-1459-astrobot-blue-fmv-gpu-present.webp`](prosper/docs/screenshots/issue-1459-astrobot-blue-fmv-gpu-present.webp)

## 2026-07-30

### issue-1471-library-empty.png

<p align="center"><img src="prosper/docs/screenshots/issue-1471-library-empty.webp" alt="issue 1471 library empty"></p>

fix(app): address review findings on the library view

`f5ffe44d` · [`prosper/docs/screenshots/issue-1471-library-empty.webp`](prosper/docs/screenshots/issue-1471-library-empty.webp)

### issue-1471-library-scrolled.png

<p align="center"><img src="prosper/docs/screenshots/issue-1471-library-scrolled.webp" alt="issue 1471 library scrolled"></p>

fix(app): address review findings on the library view

`f5ffe44d` · [`prosper/docs/screenshots/issue-1471-library-scrolled.webp`](prosper/docs/screenshots/issue-1471-library-scrolled.webp)

### issue-1471-library-grid.png

<p align="center"><img src="prosper/docs/screenshots/issue-1471-library-grid.webp" alt="issue 1471 library grid"></p>

feat(app): draw the game library with Dear ImGui

`352a2a0b` · [`prosper/docs/screenshots/issue-1471-library-grid.webp`](prosper/docs/screenshots/issue-1471-library-grid.webp)

### issue-1459-astrobot-linux-indirect-title.png

<p align="center"><img src="prosper/docs/screenshots/issue-1459-astrobot-linux-indirect-title.webp" alt="issue 1459 astrobot linux indirect title"></p>

gpu: execute AGC indirect work after producers

`53598b4c` · [`prosper/docs/screenshots/issue-1459-astrobot-linux-indirect-title.webp`](prosper/docs/screenshots/issue-1459-astrobot-linux-indirect-title.webp)

## 2026-07-29

### issue-1469-drop-messenger.png

<p align="center"><img src="prosper/docs/screenshots/issue-1469-drop-messenger.webp" alt="issue 1469 drop messenger"></p>

docs(app): interactive-open evidence screenshots (#1469)

`2b329eb7` · [`prosper/docs/screenshots/issue-1469-drop-messenger.webp`](prosper/docs/screenshots/issue-1469-drop-messenger.webp)

### issue-1469-picker-messenger.png

<p align="center"><img src="prosper/docs/screenshots/issue-1469-picker-messenger.webp" alt="issue 1469 picker messenger"></p>

docs(app): interactive-open evidence screenshots (#1469)

`2b329eb7` · [`prosper/docs/screenshots/issue-1469-picker-messenger.webp`](prosper/docs/screenshots/issue-1469-picker-messenger.webp)

### issue-1469-reject-not-a-title.png

<p align="center"><img src="prosper/docs/screenshots/issue-1469-reject-not-a-title.webp" alt="issue 1469 reject not a title"></p>

docs(app): interactive-open evidence screenshots (#1469)

`2b329eb7` · [`prosper/docs/screenshots/issue-1469-reject-not-a-title.webp`](prosper/docs/screenshots/issue-1469-reject-not-a-title.webp)

### issue-1469-relaunch-blasphemous2.png

<p align="center"><img src="prosper/docs/screenshots/issue-1469-relaunch-blasphemous2.webp" alt="issue 1469 relaunch blasphemous2"></p>

docs(app): interactive-open evidence screenshots (#1469)

`2b329eb7` · [`prosper/docs/screenshots/issue-1469-relaunch-blasphemous2.webp`](prosper/docs/screenshots/issue-1469-relaunch-blasphemous2.webp)

### issue-1459-astrobot-worldmap-current.png

<p align="center"><img src="prosper/docs/screenshots/issue-1459-astrobot-worldmap-current.webp" alt="issue 1459 astrobot worldmap current"></p>

docs: capture current Astro Bot world map

`14953eeb` · [`prosper/docs/screenshots/issue-1459-astrobot-worldmap-current.webp`](prosper/docs/screenshots/issue-1459-astrobot-worldmap-current.webp)

### issue-1466-astrobot-direct-tile.png

<p align="center"><img src="prosper/docs/screenshots/issue-1466-astrobot-direct-tile.webp" alt="issue 1466 astrobot direct tile"></p>

perf(gpu): tile mapped storage images directly

`1d60f71e` · [`prosper/docs/screenshots/issue-1466-astrobot-direct-tile.webp`](prosper/docs/screenshots/issue-1466-astrobot-direct-tile.webp)

## 2026-07-26

### issue-1287-hall-live-fixed.png

<p align="center"><img src="prosper/docs/screenshots/issue-1287-hall-live-fixed.webp" alt="issue 1287 hall live fixed"></p>

docs: live Blue Prince gameplay at oracle parity (#1287 rung-5 evidence) (#1438)

`67760515` · [`prosper/docs/screenshots/issue-1287-hall-live-fixed.webp`](prosper/docs/screenshots/issue-1287-hall-live-fixed.webp)

### issue-1287-hall-live-vs-oracle.png

<p align="center"><img src="prosper/docs/screenshots/issue-1287-hall-live-vs-oracle.webp" alt="issue 1287 hall live vs oracle"></p>

docs: live Blue Prince gameplay at oracle parity (#1287 rung-5 evidence) (#1438)

`67760515` · [`prosper/docs/screenshots/issue-1287-hall-live-vs-oracle.webp`](prosper/docs/screenshots/issue-1287-hall-live-vs-oracle.webp)

### issue-1287-manor-approach-live.png

<p align="center"><img src="prosper/docs/screenshots/issue-1287-manor-approach-live.webp" alt="issue 1287 manor approach live"></p>

docs: live Blue Prince gameplay at oracle parity (#1287 rung-5 evidence) (#1438)

`67760515` · [`prosper/docs/screenshots/issue-1287-manor-approach-live.webp`](prosper/docs/screenshots/issue-1287-manor-approach-live.webp)

### issue-1427-hall-geometry-restored.png

<p align="center"><img src="prosper/docs/screenshots/issue-1427-hall-geometry-restored.webp" alt="issue 1427 hall geometry restored"></p>

fix(render): upload a buffer binding's whole declared range, not the first 1 MiB (#1429)

`323c5244` · [`prosper/docs/screenshots/issue-1427-hall-geometry-restored.webp`](prosper/docs/screenshots/issue-1427-hall-geometry-restored.webp)

### issue-1427-oracle-before-after.png

<p align="center"><img src="prosper/docs/screenshots/issue-1427-oracle-before-after.webp" alt="issue 1427 oracle before after"></p>

fix(render): upload a buffer binding's whole declared range, not the first 1 MiB (#1429)

`323c5244` · [`prosper/docs/screenshots/issue-1427-oracle-before-after.webp`](prosper/docs/screenshots/issue-1427-oracle-before-after.webp)

### issue-1287-hall-materials-fixed.png

<p align="center"><img src="prosper/docs/screenshots/issue-1287-hall-materials-fixed.webp" alt="issue 1287 hall materials fixed"></p>

docs: Blue Prince hall with correct materials (#1287 milestone frame) (#1418)

`83e98a6f` · [`prosper/docs/screenshots/issue-1287-hall-materials-fixed.webp`](prosper/docs/screenshots/issue-1287-hall-materials-fixed.webp)

## 2026-07-25

### issue-1334-hall-default-tonemapped.png

<p align="center"><img src="prosper/docs/screenshots/issue-1334-hall-default-tonemapped.webp" alt="issue 1334 hall default tonemapped"></p>

fix(gpu): GPU-copy the MSAA resolve into the destination persistent image (#1382)

`af21d480` · [`prosper/docs/screenshots/issue-1334-hall-default-tonemapped.webp`](prosper/docs/screenshots/issue-1334-hall-default-tonemapped.webp)

### issue-1287-hall-bundle-tonemapped.png

<p align="center"><img src="prosper/docs/screenshots/issue-1287-hall-bundle-tonemapped.webp" alt="issue 1287 hall bundle tonemapped"></p>

docs: current Blue Prince hall frames for the #1287 oracle request (#1375)

`9e22c190` · [`prosper/docs/screenshots/issue-1287-hall-bundle-tonemapped.webp`](prosper/docs/screenshots/issue-1287-hall-bundle-tonemapped.webp)

### issue-1287-hall-magenta-prosper.png

<p align="center"><img src="prosper/docs/screenshots/issue-1287-hall-magenta-prosper.webp" alt="issue 1287 hall magenta prosper"></p>

docs: current Blue Prince hall frames for the #1287 oracle request (#1375)

`9e22c190` · [`prosper/docs/screenshots/issue-1287-hall-magenta-prosper.webp`](prosper/docs/screenshots/issue-1287-hall-magenta-prosper.webp)

### issue-1287-hall-night-prosper.png

<p align="center"><img src="prosper/docs/screenshots/issue-1287-hall-night-prosper.webp" alt="issue 1287 hall night prosper"></p>

docs: current Blue Prince hall frames for the #1287 oracle request (#1375)

`9e22c190` · [`prosper/docs/screenshots/issue-1287-hall-night-prosper.webp`](prosper/docs/screenshots/issue-1287-hall-night-prosper.webp)

### issue-1287-hall-nobatch-live.png

<p align="center"><img src="prosper/docs/screenshots/issue-1287-hall-nobatch-live.webp" alt="issue 1287 hall nobatch live"></p>

docs: current Blue Prince hall frames for the #1287 oracle request (#1375)

`9e22c190` · [`prosper/docs/screenshots/issue-1287-hall-nobatch-live.webp`](prosper/docs/screenshots/issue-1287-hall-nobatch-live.webp)

### issue-1287-vestibule-prosper.png

<p align="center"><img src="prosper/docs/screenshots/issue-1287-vestibule-prosper.webp" alt="issue 1287 vestibule prosper"></p>

docs: current Blue Prince hall frames for the #1287 oracle request (#1375)

`9e22c190` · [`prosper/docs/screenshots/issue-1287-vestibule-prosper.webp`](prosper/docs/screenshots/issue-1287-vestibule-prosper.webp)

### issue-1356-gris-title.png

<p align="center"><img src="prosper/docs/screenshots/issue-1356-gris-title.webp" alt="issue 1356 gris title"></p>

feat: bring GRIS and Cobra to title with audio (#1368)

`6fd8be05` · [`prosper/docs/screenshots/issue-1356-gris-title.webp`](prosper/docs/screenshots/issue-1356-gris-title.webp)

### issue-1356-space-adventure-cobra-title.png

<p align="center"><img src="prosper/docs/screenshots/issue-1356-space-adventure-cobra-title.webp" alt="issue 1356 space adventure cobra title"></p>

feat: bring GRIS and Cobra to title with audio (#1368)

`6fd8be05` · [`prosper/docs/screenshots/issue-1356-space-adventure-cobra-title.webp`](prosper/docs/screenshots/issue-1356-space-adventure-cobra-title.webp)

### dragon-quest-vii-title.png

<p align="center"><img src="assets/screenshots/dragon-quest-vii-title.webp" alt="dragon quest vii title"></p>

docs: publish Dragon Quest VII title capture

`43ff887f` · [`assets/screenshots/dragon-quest-vii-title.webp`](assets/screenshots/dragon-quest-vii-title.webp)

### issue-1352-wall-shading-after.png

<p align="center"><img src="prosper/docs/screenshots/issue-1352-wall-shading-after.webp" alt="issue 1352 wall shading after"></p>

fix(gpu): DEPTH_CLEAR_ENABLE acts only through the enabled depth-write path (#1354)

`7eb15f24` · [`prosper/docs/screenshots/issue-1352-wall-shading-after.webp`](prosper/docs/screenshots/issue-1352-wall-shading-after.webp)

### issue-1352-wall-shading-before.png

<p align="center"><img src="prosper/docs/screenshots/issue-1352-wall-shading-before.webp" alt="issue 1352 wall shading before"></p>

fix(gpu): DEPTH_CLEAR_ENABLE acts only through the enabled depth-write path (#1354)

`7eb15f24` · [`prosper/docs/screenshots/issue-1352-wall-shading-before.webp`](prosper/docs/screenshots/issue-1352-wall-shading-before.webp)

## 2026-07-24

### blue-prince-title.png

<p align="center"><img src="assets/screenshots/blue-prince-title.webp" alt="blue prince title"></p>

Add Blue Prince and Terminator docs screenshots (#1342)

`28cc99ba` · [`assets/screenshots/blue-prince-title.webp`](assets/screenshots/blue-prince-title.webp)

### terminator-title.png

<p align="center"><img src="assets/screenshots/terminator-title.webp" alt="terminator title"></p>

Add Blue Prince and Terminator docs screenshots (#1342)

`28cc99ba` · [`assets/screenshots/terminator-title.webp`](assets/screenshots/terminator-title.webp)

### terminator.png

<p align="center"><img src="assets/screenshots/terminator.webp" alt="terminator"></p>

Add Blue Prince and Terminator docs screenshots (#1342)

`28cc99ba` · [`assets/screenshots/terminator.webp`](assets/screenshots/terminator.webp)

### gta5-main-menu.png

<p align="center"><img src="assets/screenshots/gta5-main-menu.webp" alt="gta5 main menu"></p>

docs: show GTA V current renderer state (#1339)

`70bab8f9` · [`assets/screenshots/gta5-main-menu.webp`](assets/screenshots/gta5-main-menu.webp)

### gta5-title.png

<p align="center"><img src="assets/screenshots/gta5-title.webp" alt="gta5 title"></p>

docs: show GTA V current renderer state (#1339)

`70bab8f9` · [`assets/screenshots/gta5-title.webp`](assets/screenshots/gta5-title.webp)

### blasphemous2-title.png

<p align="center"><img src="assets/screenshots/blasphemous2-title.webp" alt="blasphemous2 title"></p>

docs: refresh public README + COMPATIBILITY with screenshots and current status

`795e609d` · [`assets/screenshots/blasphemous2-title.webp`](assets/screenshots/blasphemous2-title.webp)

### blasphemous2.png

<p align="center"><img src="assets/screenshots/blasphemous2.webp" alt="blasphemous2"></p>

docs: refresh public README + COMPATIBILITY with screenshots and current status

`795e609d` · [`assets/screenshots/blasphemous2.webp`](assets/screenshots/blasphemous2.webp)

### dead-cells-title.png

<p align="center"><img src="assets/screenshots/dead-cells-title.webp" alt="dead cells title"></p>

docs: refresh public README + COMPATIBILITY with screenshots and current status

`795e609d` · [`assets/screenshots/dead-cells-title.webp`](assets/screenshots/dead-cells-title.webp)

### dead-cells.png

<p align="center"><img src="assets/screenshots/dead-cells.webp" alt="dead cells"></p>

docs: refresh public README + COMPATIBILITY with screenshots and current status

`795e609d` · [`assets/screenshots/dead-cells.webp`](assets/screenshots/dead-cells.webp)

### evergate-title.png

<p align="center"><img src="assets/screenshots/evergate-title.webp" alt="evergate title"></p>

docs: refresh public README + COMPATIBILITY with screenshots and current status

`795e609d` · [`assets/screenshots/evergate-title.webp`](assets/screenshots/evergate-title.webp)

### evergate.png

<p align="center"><img src="assets/screenshots/evergate.webp" alt="evergate"></p>

docs: refresh public README + COMPATIBILITY with screenshots and current status

`795e609d` · [`assets/screenshots/evergate.webp`](assets/screenshots/evergate.webp)

### messenger-title.png

<p align="center"><img src="assets/screenshots/messenger-title.webp" alt="messenger title"></p>

docs: refresh public README + COMPATIBILITY with screenshots and current status

`795e609d` · [`assets/screenshots/messenger-title.webp`](assets/screenshots/messenger-title.webp)

### messenger.png

<p align="center"><img src="assets/screenshots/messenger.webp" alt="messenger"></p>

docs: refresh public README + COMPATIBILITY with screenshots and current status

`795e609d` · [`assets/screenshots/messenger.webp`](assets/screenshots/messenger.webp)

## 2026-07-19

### issue-897-astrobot-linux-natural-opening-midfade.png

<p align="center"><img src="prosper/docs/screenshots/issue-897-astrobot-linux-natural-opening-midfade.webp" alt="issue 897 astrobot linux natural opening midfade"></p>

docs(astrobot): attach natural Linux graphics captures

`c7ed9204` · [`prosper/docs/screenshots/issue-897-astrobot-linux-natural-opening-midfade.webp`](prosper/docs/screenshots/issue-897-astrobot-linux-natural-opening-midfade.webp)

### issue-897-astrobot-linux-natural-opening-visible.png

<p align="center"><img src="prosper/docs/screenshots/issue-897-astrobot-linux-natural-opening-visible.webp" alt="issue 897 astrobot linux natural opening visible"></p>

docs(astrobot): attach natural Linux graphics captures

`c7ed9204` · [`prosper/docs/screenshots/issue-897-astrobot-linux-natural-opening-visible.webp`](prosper/docs/screenshots/issue-897-astrobot-linux-natural-opening-visible.webp)

## 2026-07-18

### issue-825-astrobot-windows-sony-presents.png

<p align="center"><img src="prosper/docs/screenshots/issue-825-astrobot-windows-sony-presents.webp" alt="issue 825 astrobot windows sony presents"></p>

docs(astrobot): attach Windows progress captures

`a0620f7a` · [`prosper/docs/screenshots/issue-825-astrobot-windows-sony-presents.webp`](prosper/docs/screenshots/issue-825-astrobot-windows-sony-presents.webp)

### issue-825-astrobot-windows-title.png

<p align="center"><img src="prosper/docs/screenshots/issue-825-astrobot-windows-title.webp" alt="issue 825 astrobot windows title"></p>

docs(astrobot): attach Windows progress captures

`a0620f7a` · [`prosper/docs/screenshots/issue-825-astrobot-windows-title.webp`](prosper/docs/screenshots/issue-825-astrobot-windows-title.webp)

## 2026-07-17

### issue-825-astrobot-linux-sony-presents.png

<p align="center"><img src="prosper/docs/screenshots/issue-825-astrobot-linux-sony-presents.webp" alt="issue 825 astrobot linux sony presents"></p>

docs(astrobot): attach Linux loading screenshot

`6b45f80f` · [`prosper/docs/screenshots/issue-825-astrobot-linux-sony-presents.webp`](prosper/docs/screenshots/issue-825-astrobot-linux-sony-presents.webp)
