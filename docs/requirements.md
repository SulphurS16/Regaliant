# System requirements

[Back to the main page](../README.md)

| | At least | Better |
| --- | --- | --- |
| System | Windows 10, 64-bit | Windows 11 |
| Processor | Four cores and eight threads with AVX2, Intel Core 4th generation or AMD Ryzen | Six cores or more |
| Memory | 16 GB | 16 GB |
| Graphics card | Vulkan 1.3 and 4 GB | 8 GB or more |

## Tested

One PC with a Ryzen 9 5900X, 32 GB of memory, an NVIDIA RTX 4090 and Windows 11. Smaller cards were simulated on it. That shows how much memory the game needs, not how fast a smaller card is. On another PC with an RTX 3070 Ti, a processor with eight threads and Windows 10 an earlier build of this version was played for two hours.

- The game takes about 5 GB of memory. At 2560x1440 it uses 7 to 11 GB of graphics memory where the card has it.
- With less graphics memory it keeps only what it needs. A card with 6 GB held the tested places at 1920x1080, and one with 4 GB with smaller textures.
- With 16 GB of memory, leave Windows' page file on automatic and about 30 GB free on the system drive.
- AMD and Intel graphics cards and Intel processors have not been tested with this version. The port uses only standard Vulkan features on these cards.
- Intel's built-in graphics from before Arc, such as UHD and Iris Xe, can't run the port yet, with any driver.
- DLSS needs an NVIDIA RTX card. DLSS Frame Generation needs an RTX 40 or 50, and 3x and 4x need an RTX 50. Other cards have FSR and XeSS, which need Microsoft's Visual C++ Runtime. Most PCs have it.
