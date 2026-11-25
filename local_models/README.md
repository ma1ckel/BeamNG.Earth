# Your own 3D objects (local models)

Besides the models of the open library [3dmr.eu](https://3dmr.eu), the server places your own models wherever
you want them: a mast, a monument, a building of your town nobody has uploaded yet. This folder is an example
(`fire_tower_20m.stl`, a 20 m fire lookout tower, and its entry in `local_models.json`).

1. Find the game's user folder (Windows: `%LOCALAPPDATA%\BeamNG\BeamNG.drive\current`, Linux / Proton:
   `~/.local/share/BeamNG/BeamNG.drive/current`) and in it `temp\beamngEarth\threedmr_cache\` (the server
   makes it the first time it looks for models; make it yourself if it is not there yet).
2. Put your model file there: a binary `.stl` (one colour) or a `.glb` (glTF 2.0 binary, with its textures).
   Units are metres; up is +Z for an STL, +Y for a glTF (as exported). The middle of its outline (its
   bounding box seen from above) stands at the given position, its floor on the ground. It is not
   turned: face it the way you want in your modelling tool (+X east, +Y north for an STL).
3. Add an entry for it to `local_models.json` in the same folder (a JSON list, one entry per model):

   ```json
   [
     {
       "file": "fire_tower_20m.stl",
       "lat": 50.24378,
       "lon": 137.93470,
       "factor": [0.784, 0.063, 0.18],
       "title": "Fire lookout tower, 20 m"
     }
   ]
   ```

   - `file`: the model's file name in that folder;
   - `lat`, `lon`: where it stands (degrees, WGS84: right-click on openstreetmap.org, "Show address");
   - `factor` (optional): its colour as sRGB `[r, g, b]` from 0 to 1 (for an STL, which has none of its own);
   - `title` (optional): a name, for you and the log.
4. Drive there (the tiles already loaded keep what they were built with: drive away and back). Places
   visited before are built again: the server's caches know the catalog and its files.

Procedural buildings whose footprint lies under the model are left out, so they do not poke through it.
Historic city walls drawn from the map (`citywalls.py`) are cut the same way under the model's outline, so a
detailed Muralla mesh does not sit inside a second procedural curtain.

## Example: Muralla romana de Lugo

Mapped city walls already appear worldwide as procedural stone curtains (height and `wall:thickness` from
OpenStreetMap). For a photoreal stand-in of Lugo's Roman walls ([relation 1225220](https://www.openstreetmap.org/relation/1225220)):

1. Obtain or author a `.glb` (or binary `.stl`) under a licence you can use (CC0 or CC BY 4.0 if you will share it).
   Keep the mesh in metres; the whole ring is about 2 km around — stay under the server's ~1000 m model-width
   limit, or split into sections if needed.
2. Put the file in `temp\beamngEarth\threedmr_cache\` and add an entry to `local_models.json` there, for example:

   ```json
   {
     "file": "muralla_lugo.glb",
     "lat": 43.01144,
     "lon": -7.55782,
     "title": "Muralla romana de Lugo"
   }
   ```

   Use the ring's centre (or a point that matches how the model was authored). Drive away and back so the tile
   rebuilds; procedural wall segments under the model are suppressed.
3. To share it with every player: upload to [3dmr.eu](https://3dmr.eu) and tag the OSM relation with
   `3dmr=<id>` (same as any other landmark below).

## Sharing a model with everyone

Upload it to [3dmr.eu](https://3dmr.eu) (an OpenStreetMap account is the login; choose the licence, CC0 or
CC BY 4.0) and tag the OpenStreetMap object it stands for with `3dmr=<the model's id>`. Every BeamNG.Earth
player then gets it where it stands, downloaded when they first drive near it. 3dmr.eu's guide asks for
metres and the model's front towards the south; the server also turns it to match the OpenStreetMap
building's outline.
