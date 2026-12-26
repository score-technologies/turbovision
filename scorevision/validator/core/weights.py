import asyncio
import gc
import math
import os
import signal
import time
import traceback
from functools import lru_cache
from logging import getLogger
from pathlib import Path
import aiohttp
import bittensor as bt
from scorevision.utils.settings import get_settings
from scorevision.utils.windows import get_current_window_id
from scorevision.utils.prometheus import (
    LASTSET_GAUGE,
    CACHE_DIR,
    CACHE_FILES,
    CURRENT_WINNER,
    VALIDATOR_BLOCK_HEIGHT,
    VALIDATOR_LOOP_TOTAL,
    VALIDATOR_LAST_BLOCK_SUCCESS,
    VALIDATOR_WEIGHT_FAIL_TOTAL,
    VALIDATOR_CACHE_BYTES,
    VALIDATOR_WINNER_SCORE,
    VALIDATOR_COMMIT_TOTAL,
    VALIDATOR_LAST_LOOP_DURATION_SECONDS,
    VALIDATOR_SIGNER_REQUEST_DURATION_SECONDS,
)
from scorevision.utils.bittensor_helpers import (
    reset_subtensor,
    get_subtensor,
    on_chain_commit_validator_retry,
    _already_committed_same_index,
)
from scorevision.utils.blacklist import BlacklistAPI, fetch_blacklisted_hotkeys
from scorevision.utils.compliance_failures import fetch_compliance_failure_tuples
from scorevision.utils.cloudflare_helpers import (
    ensure_index_exists,
    build_public_index_url_from_public_base,
    prune_sv,
    put_inactive_miners,
    put_winners_snapshot,
)
from scorevision.utils.manifest import (
    get_current_manifest,
    Manifest,
    load_manifest_from_public_index,
)
from scorevision.validator.payload import extract_elements_from_manifest
from scorevision.validator.scoring import days_to_blocks
from scorevision.validator.winner import get_winner_for_element

logger = getLogger(__name__)
shutdown_event = asyncio.Event()

PRIVATE_TRACK_RANKED_WEIGHT_SHARES = (0.80, 0.15, 0.05)
PUBLIC_INACTIVE_MIN_SHARDS = 30
PRIVATE_INACTIVE_MIN_SHARDS = 20

HARDCODED_BLACKLIST_HOTKEYS: set[str] = {
    "5DvY7cxtAvUeA2Goq26LNyzqSfPyjfY9SUsD4bgJa5PMnVNa",
    "5CMaFwgm2rPka66iUcgAa2SpBPskk6KqAGWZeKVx8APLnqTZ",
    "5CfGbGvZz6YUUPT84ntoGHANy1ddk9xGJiaQZVEb9Qi57Foc",
    "5CG3NLAVRzs1uxqFHTjUaSESW4N7PLFYrRosjuh7JRKFoYmi",
    "5CqKodaU2F5atWnLBivA2TeQWoJ9jxfPwADQ2HAWfAQHNsZV",
    "5CmCgAKAW1B3YmBDeVJxxd2MbhMeC6n1esJsVFdb2qUvD55r",
    "5Fnx48i6A6KtN9a8pAxQDZDQo3Z49JeviaLkcJUbLB9yCM4Q",
    "5HBK3g2PURYZ99ufLRCfoqEga6ScT8KzVerxk54BELF7hZvu",
    "5FZiTikQum61QyzWaaGmsiKmH1eX2jLcZ61V2E2WBg1QAAYV",
    "5C81gi3bXLbAWccH6VFY5T7BNhv9usEMdtwxHUVqeFPJ3zy9",
    "5Gj9pWjksQXkuaoVxHRaKN1pmgQYiUddrNweY3SFBWMGo2QD",
    "5FkPaJTKgBr3rXX1YUt952ejVnwui4RZHoafBoR6txGkrSc3",
    "5GYVPC5tTnHEtqZ4qVCHfyRFmQ1SDHHo9nwECphftrN8wbRG",
    "5FkF684znSsYy1bjsaTDYpZDYN983Z5kavsvv6bNYyuNZQHy",
    "5GNvBDx7qBcUUM3EwLTD2a5qVyFcjKs7Nf2zk2qxL1xPsXCw",
    "5DvuNyrQQuDmzBMUDVNsRJSXBMxuBKAuKiJQUiTMAgTJoDoF",
    "5HeKKwL1jyZnKUxSxLjVGxkioHCV2bCci6eEN1Qdd81APg4a",
    "5GE4vXbuK7Q53AgSmwdPGrRrzUmjM4415K9JsbugS2JmcMgG",
    "5F1mgNNNzFBjmGnq1i5SP6svoSxq2n9wp4WhA2DG9ttUKwD8",
    "5DjwjwAhLGnuLYXFMtP5VuCeLiczEQmctiW1FMgBDkHKzhCf",
    "5HddqPvyeF1E5FYZTiyaKQA85mprWfoP6d3GriXvks8vJXUG",
    "5CVBjijH1eey2KobTcQJNBSBAFX5PtvdnqXKLZWswddvphMs",
    "5CcLYznNrKLATjs3aV8USd58wCtD6keQYqmRTrtChBGU8T8C",
    "5DUY4UEpn8EGewfezEKwFo4SfRn11mv6f1N2U8nw1LuMkA9q",
    "5GiwVmxPXh35sWtGJTjE8YKpRy1dc9MvM1VPrgtPMpmmEoxz",
    "5EjVevWZ8RD7ks8BX4YXXpJxSCasbSYitKHrQ1CqhQGp6JZu",
    "5Ec6P4FZZqDHGfrD2iqa3kFAR83rqsPJRHSJtkmrcdwjBYkZ",
    "5DhGGmDn7RrEjexDjSsRT5qWUMurt74esHqWKNyk8sYsaHQb",
    "5CPKYUx11qM4CLJPu6UDMutEvB7VT4QA1BxhoEh5t27DvEBQ",
    "5C4w41JTTSC3W7UPWmeppKDGTJNqAu2k7Nx7z12AZEGBXBrq",
    "5CArLgrxQ4GLPuMzb9Y7gYCfvuGotL69b7iTvXVKdv649kM9",
    "5CG2b2zJdd2sivzb3AEfDyVoEK4aJBtSbuw94ZaLRkMaoY9b",
    "5CJQPab55wqeCttjiDkwg16b5GR7voxADPu3VHPhVNWV8xEe",
    "5CJUrDvci5uSJTrN18T7r2YTavkV3FrzmsGsvnaUsrWRJcsT",
    "5CJs8X2cHSRXSdUKYrCrCcevK5LkmNfiEb55XEgkZNcnFtAD",
    "5CSZqok1zmt2VBpAqgsFrByLoysbzViF4JJir4jSiHaB3qbz",
    "5CUyvfyBFJoKJwvAMhnYWet8LvNdcG6K1VsgVrMQevRKfHUw",
    "5CZhET3dLGyLohLTQsjpMNSVssQ1g88xBoDAEMc9LMukpRDH",
    "5CiVzdvZCyj2PEit6e7RSnhMVXY5xu3tWX5hNQhgRUbQ1A3L",
    "5CkzEqsuUVVNW9KaruNgDSwohu2Z3j1HGmoDARGqCJCN5bDS",
    "5CoXyequMzZrEkkA6MwfMTuxVNXWUr14NGujoa3cdg3EdRub",
    "5CqkPf821oWrUNTiEjhhWLxnUBXiRf9Jr35bmrWDfB6nqSo3",
    "5D7nuaXR8Lrctp11GYYMEqckXEKLXLhqxuaEh7vzi6XJGn4D",
    "5DcbFpyCwLyXm3Xfu5izpp96DxtJefMjQRV5AyRYtDeLffv6",
    "5DeuvQnD3fFiFpXqEYLc3PgbvLBQKtnqRURpvik8usVS6yup",
    "5Dh9t36JU9oHSDyJ44XQP7xsDXGeChVZwLHqXUZdtTNagy8B",
    "5Do6BUVP3WjXe1PKESKXaCQa6afbt1At8gpgJ2THZVZeYxCX",
    "5DoHgTu9SzA6UzXMHnikoiYfXqGBBzTZofwvKgs34GPW5Q5q",
    "5E1jXkTmZw3nXfPEJYFuR9yLfkAeB6iLN7Jpy7pTpoWqkeVG",
    "5E1mJeKatTvGwACF8fy4VaxcjzCSFw3HxSyXYCYaWE7cSDFs",
    "5E51HuZ8a4eU2VYQfZdeMJWDULo55uxfm9UQ87JxTMsUXk1b",
    "5E7ND4HnnMYcYHJCfBgrvtQ1P9HaKMGekAWpXvozgK9o4vQX",
    "5E7vhYAhLgK1HiEJJF161eQHZDxUyu41Rs4uV2vXD678Xj9A",
    "5EADUbTATkEAR5fUcgjXadU9ogmfMMgneTbMNtqgde6i8qDB",
    "5EFAp9FRCYf3yweHT2XURVxP4A12nkhmoQpAXmSYz7dw5XhH",
    "5EKumErdDteNgd8d1tmTYLvAFD7thmXSzLvZTcnR58L1JDqE",
    "5EM1F7mEnqXNpd29NWaGKjcJcBNXrw2V21zW5wHNiZTUGkUJ",
    "5ENxR9bSU6SUtrzoaYJTw2TuBYuae4J2g4FLGE5mrn3SHbti",
    "5EPidbuDHyHZ8VYp78toNrsfUDjnz6W5s6XPgNK42Uh9Y9ta",
    "5EgrCbU1QDDsJndnXW6h3AdxfQX1TZ32j5ZruA5UN2vr4FbR",
    "5EpucAdQFp69BsUYfBfVtEuwiqTU7XawirpqUDZkKjMYAdUU",
    "5Eq9YMcRPjkM3WXXY5ndGKcsfsFfhdgN1cmKDRtRiw2EU9XN",
    "5EyABxgVHqJfuHPJgtdVCfR59ar9VBcmkKihw9aCKkim84w5",
    "5F445iMiCMXUjdKRP1VtEPN59n1fAScYmFgULLquHYXq2z3Q",
    "5F6rXye5FgReC1HpLGmEVcrDHxVLnKPahce93884zday93nw",
    "5FEeLFMj2J6NpPxNoTC7JauPgF62WwM1ZKGxKk3Ku5NWw1oE",
    "5FLoBSkmzy7Ab8m1RXUk3XnZBVGNm513XaX89TthD9yMHKmg",
    "5FWASJ39z6x77RAHeDNWBd8cdY9zBmAVeXrkVDUxadhkb3Hy",
    "5FWXv1FruZZMyvBNN5QS76aLeJyHbuVaAYGhf8QCZbiotSo4",
    "5Fe2qtT9rfXobCTMQdQHQRRtXiHf3eurDXcHgzW1SgZNKCGe",
    "5FeNceWkA6i3NZcPMiosoMm8Xg8JQV2kd8C6qqWsTo4EVX4x",
    "5FxgJ7PgLKpSm5sKDZv9GCw98txhcJF6FXoBuz83KP62xQVZ",
    "5G1e9VQ6LejttBRQrZbdiwMw7WamXoSLAMLVnYmS3KvGPrS9",
    "5G4GaDSzeUTjNmWVgUozJZemz6LwhJZgMro857ZZbG3H1Kc8",
    "5GHaqTTSkxswM2qierqWktdsQWU6neYVn1es2ikPSXLtCaqt",
    "5GNxJ6m12jE6B5EiLYn69Gm9bSniKSJcDHasFMccjpBPPY93",
    "5GTf2GH5fBUacCbhMDXEYcqcYhcKcpxwTY71zVAXVFoty9ta",
    "5GUFy8ExgLdxc19iujsZ77AMD4EnBc6SKEQxqdpHgG1Vyp9h",
    "5GW4y7frkK1xWtEVVHbfSVqX7Kn7BFLkAyE8v3Yrx4t9gWyP",
    "5GbZHx8x1MXfUfYkqFpHESxWvA7ntER8XzxprDW7ZU2Nfmse",
    "5GcE2NMgHc48gGpR4UQiqDyXuNKLaVeMBrVrfuZovwu8JbLQ",
    "5GgyWAHE75Jihopn5CoVJN2Atx8ziE4azHjNg7Pg2vukZPXj",
    "5GhKqFVfu5WtSWGNQM9vShBHQaGGVLsMSo1FUhJgVDCwJNWJ",
    "5GhUm2HABYgSC3PUyBuKexQ47cT3RBnSsgq7ZVPfRV5H6qNy",
    "5GjbnhyzsVqqEoTyrGDeeFMDYMQKmEFi4SiMx4BjpBvUdiJp",
    "5GnMCUJEgu7gjkSGeXh1SjAnfT3hQ8TyC41jDa4KXAij9L7v",
    "5GvTPBc4STfxQXKEfzHZ9Red5rQeGHPe4uRK7HwsYeoseTRJ",
    "5Gxhdw5P7pLsBh3ENS4Dhbq9GT7PjxCDBUfZoqgrf7wPxRfH",
    "5H1m3gqCizC9CQs9YJm7SzQn6annTPFpcVt2BHHUohS7muJe",
    "5HEq9QZi76QLBWEsoeLaWcR68SBHqRenDMX7drhxCMGqmkqd",
    "5HGkB6iXTzBRXhmu26dTbjbTvuw2yHQoKSn15xk5PLMYj2kg",
    "5HGnVLcmPKxAgVq86GRDyKXV4GJnENdiS1auELW8XnP54FcG",
    "5HNLwiZCrqMBT5pTfUz1DtSzVYWeKkQgGuuQzBVLtf27g2wW",
    "5HR5Rc32M7aN3bLRbwetwYkL1R8CXfS7vneHxAbBtC98cEwF",
    "5Hb3gdQBngfuyXj628VECqri2X8XZSdErSFae2bjUB3JYm14",
    "5Hm9t1qUqQY968Avw4K8W9KgZbrJptBNpybEdhvVw9pKE3Bz",
    "5C5GPfX1KjgR1YDPBCADcnR28UQy25CJw1tkcQVVvJ7ZPSzr",
    "5CSkm9JvkqQnTCzUNsEmqWJUiikG5eb9WkztUjcv7LG2rwoh",
    "5CY5auTcUPvymijZxHReVqNKmHs5qFt3X5MwVy1fweywV4Ay",
    "5CfFWzKM1AT47SVjRxLa7ksqdjkdCg3bsoBo221zk2WFmBiT",
    "5CqhdKhL1gDdxYBt3VUCDRJydNKucuuxZ1EHhEBfHo7GQKYh",
    "5Ct54MJJegsTgK1HbqUpZoAjvpDcoguofvtWUVAkKQeZCdL1",
    "5CtqLnDkVwVXYKh57Mmak9JqYcdnFaD23FkkFLnAT7hv6Uzb",
    "5D78MNmvXAgangdayZu3DJtRgJgdN7waddsqWZYf1byzab8R",
    "5DEykXVkAj8s5ZuX5iiBJa6X1ouQ87dAJRSd6zxcsEDz4BrA",
    "5DkJ8h2ns7EuU9KWMy93VT4JvpraeChQ1GPHWrEvYVfVFoZH",
    "5DyGLMtKtroriNA1a6WYKxrhrvKUMY3SbiGBNUtpFQ6U5RER",
    "5E1Waen8TXTK9a57xmijZD1utoTFMLfPNnbfFkvhEYX29QoX",
    "5Ec6UgVEBeMiZikciL7VogZXKBY2NJCMNZ1qY2wrLBnvvwFh",
    "5Ecqhez1dVWUW2i17Wtjdf4X3Bp71etwFXQHPrekCb7D5kpq",
    "5EpvXL4pMGBtQvZYhiYqqDzJzpQDoQazaQ85vEQFLaYL33FQ",
    "5F4kovuFSj68khx3UvGqHBu4wdH67Ua7MeeCasTeMcrNd55K",
    "5FCxLn1oe8rpyovaDMJaDAFnegZ9xf7GHATwfBZiuSZGm8RW",
    "5G1X1vih425XthcEPWY4HivRrWjvfm3nV4RByL1NGwCeuNxD",
    "5GZNy3CmgA5aCuZi361vvJBo2UskDtC8KxWr4WvgReq1DL47",
    "5Gbmes6C8SzSEnN1wuWkwdc7FVFcuaYsyhmH9F1KTXsqnzmr",
    "5GjUo4VKrjoB8AniH6Yb8gTYrLEiVCK4AfRaKVm8MLL5bdtC",
    "5Gmrj9E1xpCRr4LyKBEfRu8Av4z6tYoVnrSMUYrtfD6ZZRgv",
    "5HSsgBxtCZnXxh4gAbbW1dnZHppaJQz5aLMMnhjKardYfEKC",
    "5HmMQq7C1mbF4RBZnyR8ApkYxPzv9N3DmCMMnLhWurnrgfg8",
    "5CDJjBaLyBMfhu8K6Lhnw2kDQefHZCoY6PhLnJ6xyQqVgeh2",
    "5CJtSnidUptQDXL2YnZezjHLTLBXcYSNf1frtrqL6Lab1L2e",
    "5CPTnkL6tZDHFE9Yosb5NtdGKT9dQFjXKakJDSYwwWPmRVFu",
    "5CPa4afgmJwCiowpxZwRnXYCuxd5hzkiiFPvKen9QhhrfkEu",
    "5CnkLoW9GPnW7U4qUCoMs8KTnwxksCowRkYaXpijDKsGUhWp",
    "5CnyfWAXkTYUgQN2WV7x25fN6vqwkBcz69Bo1aiccx4wgmGp",
    "5CtWAYeVUhCL5yJa3wmizn36rvH3G3N9PJ1os7KLN8tZYUn9",
    "5CvjsiEcBkucViPGBqM5ujKaFVbKJHvxZjMzbiL6dhVD8D8X",
    "5CwZxPHK4BJF1DiGKGgXAPr7YaT2E7jxRsKtUC1tRheLqxPe",
    "5D1qRKjohLZmXnZBrsQJPRTcRqbwzqWjo9vCBjjYgCt76jQS",
    "5D2fsKigUvEToasQY2h6t23LBJwHZg876kZidyLNfnMKhyAQ",
    "5DAsjdwMt7KNT3AbpbabJws9pP28qCcBsekGZzfTLJ8kr6YW",
    "5DAvPvdUwWxhqEzL3atcDZvTn3K4RhodzFHuMYMU2tb3LvFD",
    "5DCgNKcPWsyuTXkgif2t7pUARL6nnUCHWyzTeinW4DkLz7hZ",
    "5DG7C2nNV866fDeCkHdPMsen7cgAwhip5u2Ht9KvdCdNnLqT",
    "5DHod62xkjjjXEhU1YFi6uhLdvNRfUdAuxvzck9C9WVbzFs7",
    "5DJoNcgaHNwuaapiPKpxgtuM4MdtJZBt8RTrwKC8kgjvPTfE",
    "5DPdZSFd7pphhXhkmTPJ3eFgegyAvWjtNQjM1EL9XHwf57or",
    "5DU8ufAXNMts5uJWQuDpfeEFLbbKr6BttY6RLFGQTqwQwAdn",
    "5DkgKnzjTHT6TRbkUtf7ouKAWV3mxwGzE1UjTAYQ5994gqp7",
    "5DnQj2t44B5kdMFHyC3XHYbUH9a2EymKaHTfPnvmqg1nvWHx",
    "5DobDsWYJcRcqJ1iqtNPeWWpJRrW4h61mAfA7FrEcM7Mu39W",
    "5DqpUqfckRhTuBBWcRDXfVUwanvH9jUYqum6CBLCt3554HqN",
    "5DsuyLrrQhXAN1xG37SeYm2HamusVbpjJkHYjnFXTz3NDvvc",
    "5Dtp9EFNfDVGKkGeK2ofFXgU9Ld45qFvgpQ61AA7Q77YtMYr",
    "5Dyb5SHoMu8R7XJDzZSti9QKFZUGX6qjrMSsEoJXGUM2FhqR",
    "5EA6oNocN3BrqR18ziUkegphZwVACfoJiTfX1iDJtfxbtZDq",
    "5EC6tBc1HMhBYFq6HmU4GVZU2m9waqTZMqy3UEGJ59kLFZ8T",
    "5ECb5SDts7izbE7m2YqZs7xpS6kji2YnHebKsofbikzwdPWi",
    "5ELZCEC1eEyyxRa9t8eQsQNUWEYVXMrkoAxUh2La7Cs3vX54",
    "5ERdvHYaFmd3NkEisUueBWUQZXaGgzND9ZUBp4YHpzitdvK5",
    "5ESJ2B1VPQZnfbBMBr3AdTPuqREynLBHqJLz6L4BjKSL4zmd",
    "5EWdVnKhB8WtDo3ZLpg4xbzgDtvwNCqpTXDf2idY1UB1Tdar",
    "5EcimrPEhNeaTLJMa8RTKwHj1pKFX3WikMcUtSPiui724SeW",
    "5EhE6A4pEoa8tvMKYpoQFGA3XyHS56UNjRPkJsDD9F7VKCcQ",
    "5EhsMGBW2wAF8crZCTqiEiKsoRwT1gtSbFC6M9hkUrVs844s",
    "5Ei2gooyKq2ao7h6VFAcyTC2kiRZH4wFZXeTAUka33svwcPQ",
    "5Ei5TUr7Wt5H5C3PrHHAwvtCU5LSbw4qAcihYcDmXR84xGpD",
    "5F6rdDGrjC8coWZovn7ZPeV6BE5zAJHm91SpSpuumq7yVNVs",
    "5F9ZtmdVfiR69eCi2PjVPwbLLbN3wubhvyC6TzijCbkuKdth",
    "5FZ6TWFoqGeTgHyDwSHADUnjHagFFz4dKgdSqVHdETDCT9zG",
    "5FbgmNqYt4kz61XBkc54qQW4aDaKt8R2WqG7AdcNHA4noQtX",
    "5FemNRLiMNNQgWZKQvQkKDwUEPqQs5HWYLhSsmrfpY524ggM",
    "5FnsjDaWw3zrXf3AENesMF2DUtCzNBwW125cqtzYjzT3Uhsd",
    "5Fqe2m82x4a2U3C7QuhdMtganKg4gc9TxJQSQRXKFxC2dwbe",
    "5FsPsftmEpZfp8khXBkbtD996SZCf2nQhchKqxAUC1TGLaqM",
    "5G4bixkQdDquAg67EY5ZbGf8Rt61phxxUHPp8tuRvme4u6j4",
    "5G8zekb9jbYqwsm5dDBoiZRL9T47DkijjDgaEXwjUG3sHqJa",
    "5GHhGFx2LEwyAnjWC1YJPVCJR5KcezAFZiYZ68FKMVnPWafS",
    "5GTXqaAo1dQ1Wc3PX3SCLSHJ1efGL97UYvzcyD94nRq2iwjJ",
    "5GYPmAaR2CEC2N4ewWgc7vt8yinNg261ZeXpCM7uevGzJo2A",
    "5GZVBKdNh9D64rCdZuxqU8XiEGYB67STPHZHK6xgHKN4CcJV",
    "5Gdo9k2uoSQLiBdFUi8H92NQKNKN4ZeQbYpqhD7QwepQdPmY",
    "5GeLo7dSBLWuFKZRJjVBv1aXSL93whBfN7wSH5cVPnQXkyVJ",
    "5Gp8RrS6dNFraDa7niD6uiixoPMmaRKqLmfjAm4xaCPiNwj8",
    "5Gq4Doyxqr1PaPwerNb9u77ao2i5eHRKefbyeLZmP2apBZvf",
    "5H5zvuSSgsQhPcju4Mp5vLT7BKt1NR19uGsQ2VCQmDGkf24B",
    "5HCBFJ7fAPzfApCaqVngfBh4iJCdmBZpmXTw4Z8mLrk7dzrt",
    "5HYtiA4xFcGVpY48sbHSxBUHVyYm3ZyWMoK4fhXe3Xh7s7kH",
    "5HapuYMj1uPfCqmWqrX45MDGQpdnBt7BjigQNmHaGtAYq2sA",
    "5HbHgLtqMGktKPLheHgy4TinpFtx3p24ynqjwimshaxHvAL1",
    "5Hj6oJQKvKe6cH8aB8V769HTG2hTaQ6QLyxnuVV8rY6bUMyf",
    "5HptSVpdxFPLpiMjcCFC514Jd274YismcfyfCFrAJwQKbNPb",
    "5DZQt68UFn3j4eqbXKKNNqhaCZ3vYEViNdExfAvzM8kM2CbM",
    "5EvwxftV4ijXfjbAKWTWyRjzaTd9XirPtg3rffvC4yM1smMH",
    "5FdwrXxQjbQoBkNFjgjCi6KHgMHm5FMVRDz6tnc1XAyj3Ljk",
    "5GZ2DF1rQry6DXEFSF1H63cDQyHScqXMLCzikxqsHhqKTr3w",
    "5H16k7U2xuXN2natejTz6iNPKpPEuS91kkAfcZQLqLxh2Pxh",
    "5CaPmzZTQw7eUVD53kMpR8AN4vvmj14uHApWgqPnVECPhFfe",
    "5GCVdL6Yvp6iYwuiemaLScwpvjeP5ipCG9NMiNCAbrSamLhq",
    "5CXKmmYYSj3JUG5GadcFDUXUGv6ocM9TQ8ztCqsvrb6Ltm9F",
    "5GRdJd6DqVoXEALcj4diGtpahKnv33mSDET2GRxP8BtXyJ7N",
    "5CPjh2gvderVyoS4dvxKLDYSH44hKDKobA57DZYkWRJMBCvS",
    "5DHbfyqnc8SyfaNtNJark3xHKiv4jVg37j7SL96cRdCrrC5P",
    "5DX7bHuyE8uzA4DkRuyhTViS8uMLu4SGbba3MRrg3ZPxnSDh",
    "5DXJo8CdMjCCkfv5PwCVAUz1UjwcFDGQqhtsVnHbtJqkLwbN",
    "5DcUkamiP9WW9zjYng8zpRg4XKnaxbTT6QksT86MjAiwYjGh",
    "5DkCPVeLP6MpXzFqPu4wemPQTKzcRQybB9r8NEyAdVoWG8Ci",
    "5Do2cYL26h95yzdhjw4USCt57Csy9S8GsKT4F4YedofaWh5w",
    "5Epky3i5ZxjBcYctvuefKZsuFuGbGtZSnAVk3GPjChBt8E3y",
    "5FEbiSr6otbPhhjFRqHDNsqvrKk8pxV8sLTbSSZrfeBzJKVm",
    "5FeZsuCUGm9UHiV8u1QkfqGx3SRGdPrgsjHcfNja9bSQYzu2",
    "5FkAegGN3LfvVzVAdNuvMUurJ7ZDHSTmiHuXr4Kyj2FE3g7H",
    "5GsXAGAP2VUxiASYsckMvvcWSb4zhm1Qzfo9PgELnnP487CT",
    "5H6cQgaDRYgJ1yrzK7mNyLfKTcrsNCCfHvABpYeFEqZoeH8J",
    "5C89wBPpe7A4H8D7ttgDoTxqy1LnAEtwX7NpYFTEZGgsDBV5",
    "5CCbZXva8VeQeJsrpjF3DWZPQcZaxxtpriAqAwWGjni5wvTn",
    "5CSeBYpYMriXUPL5zHNrprFparFdQsyKPk4S8dPxmiCZtv9f",
    "5CaTkYprZxCJQeR5aEKXJq5mrorC4BCkVLKzNAHQd52Y1NUg",
    "5CwW4gMAh2cqaBGqZPPdofWUXv5jJgZ31zME7V4dYYXXW1tj",
    "5Cwng2NPa4Qq7KwhxdQu8Wm5xHgUf86stXCSPH4w5svWL5Zn",
    "5DLuFCYQL3AL29sjJ9pNE4kxiwFxyzJoKT76NrTDoQrMs21v",
    "5DPJkqemBbDHfG9SnffvXF9ctWxXf9789zxRPY2A3YrDz8NM",
    "5DSLxgAUtdNLHgozDfBwhm3bWrtv62ELAGm1es18rtneTxXA",
    "5Dc8XdkrWFZ1cTwmm1b6DBhahP1CRug6BUPz3v87gDAYkTKF",
    "5DccnXYgbof5MwS7oWLCN1GhxVgptLrrBb3CvWr4drAe1Myv",
    "5DfJ1BmGSpcpfMn5Bv7ABPHpuiYsgsHFMAgW4RnRyjUuEbNv",
    "5DnknfBKNHMkYw2wXcZqZuNXbCEU1RadsFavECuibUmgAxqV",
    "5Dw4nn3fQSCNnf1KYgkRdZP1A6GdiXQt1yyP1b2zYBWuKeh3",
    "5EHT9jqaGvB4d5gDQdd1BogzRkLPuXXhPtaY8V4PNZVhUHke",
    "5ENcJMfftBLfz1um1CAS1vZyzQ1vCbEkBNG4iJZgoHPhRC1G",
    "5ENqHm4t9zhr3gfua7GNTapqQhhxjZBRuJJ3hFPDi4P3v1YQ",
    "5EPNL9KHGnzT11qoKGgxdq627rfJZLgSjAPuYzqER5Wa5VMU",
    "5EPWycKeEngyYwMybcjBg4wQsVbNayTPjeRdDdTq1Htpnfr3",
    "5ERKznLmU8QWz1ZbfVhZzPPyUg5poqry9nqi5uvfoaUt3xK3",
    "5EX5hqaKj1fcJP6SHYQViMAZxfhjBtzzefcDRpzCJkcFG9dX",
    "5EhPvNabQjq3XSQhPzrMVZztHvnxrh92mMoUYaR1HPUMbnq4",
    "5EhnmZkqsBDgv9ZYDcWRQjVUkHYnycKoNEjsRynFccGDxhoG",
    "5EsMYc8sK32DQa96bucJ9SpP6JXPdJMoaDfsQVs1BqN4uTta",
    "5F23jcTMNrqDpcfho875xyAaftqodTU3TBDB5xEvSzH9Fwhx",
    "5FBndiGA5EaXo4DHpLiVDs7vuLnG97B5wLPgKS67ZRjYJenD",
    "5FCef4ZESTW8rN26gLRtWx19vnftoSu5mwfcyMxhZvJGYo3w",
    "5FEb1tbnjAtM7NRn7ZGTZqYVpu2cb48jcEwnyxyadQ5hdK6h",
    "5FHWN3ptfgXZbHJYtontrvZx3u35tTdc6jSCthUbkszVTqGw",
    "5FW86bBmi5gRBFhfgLDAYWGY1xpCWBcHufQVypUGddu4SQs4",
    "5FpcQwN5eo5DRfQXnevMhhbNFT7iQwcqRcUNpbGnfDbVMqoq",
    "5FpuhJctjRkR3cWZbcqQMLPHDbKvqAMHSdiVZiYhCMxykD14",
    "5FvSDLnnd1KwFg4Jt4Ku6PCNPBheA3vNAgMF1b7LEdrFegWc",
    "5GL5q7V9iafpK6EPoKtZgnvYFaTgLC63jH1BmF4RP5bv25S1",
    "5GMsAMswffyKPbZwHAbXxkXWn6mSCKFCRXMwMNZyGgw8XzaM",
    "5GgxPhXTjqYCuSviqbQeYH5tEsFqUVmEawUabWcPZcfC67pz",
    "5GrjNzwJCQtY8swaRRnXUVmaaWokZybxUJmnhDGVUC4Qi68k",
    "5H6vHzfTfZDaffnKX1B8WRcYnBPLemzdQRMN68kCEpW4Vo4P",
    "5HBAYNbGxdxvH6sFswjApG2W1BpppUuoZiuUK9SQMeJTvhtg",
    "5HBq6tQGvT2dN7cqGh13iM3hHrbQBeLWcBkDtxuKNVhMzN5C",
    "5HDgWWiS2FkiKRMsdrHUZTNJxtHPsWjRwMjHYDAuwg53ajo2",
    "5HH4kCdineEBLJicUwreKMZgcn9PfBLQfno1XmxPekbCyHH8",
    "5HVY4BEW3TULhEPDhGsgW694bVTBEEFXvrR3KRfVv8uk3RTY",
    "5HWEL49pTH7q9jCs8eqp8acjykmeE1w1xBJvPj8XVnesVkCS",
    "5HZKThvsw6LzEhjud5i1VT3BEyjZWYxmqZUSfYbyqDJ23ZMA",
    "5Hn9eiK3TNPKZVcxNCew4mxtNF11xq7PRNprEae9g7hC4ddp",
    "5DPfXycuhrWtJSGKWvNak3bq1gCZbHvim8oEcYP91yxMYnZw",
    "5C4i5M3jdCzZCjDmMTjETgckgrkXNgcFZVxrehpUPEnHTwve",
    "5C4i2JtjATSiieAcphH6u9zeboqoL4Kd4Pi6XwTU8STeCcYu",
    "5CeAZYxgoaLyZ3nFUctoGLXck1YM4TCj1zE88C3G12YnFAGY",
    "5DeoLW3tD3sSDdF74VustXZoSdTvYS3hVzVzNDppuYYgd1FR",
    "5FKv1mhqFXwceR1GPwHLT86a7mKK1iET851mfvChbP1g2M8v",
    "5FXAenFTMpyWUSUzZ3MFf6Zb7TRMaeQJDdrjV8qR8uZ4Nve2",
    "5Co5KZf2s9nEJhtD76V3aFrvTAKnpmohxgRe5A2UJ54d8tve",
    "5HpTK6WfEn4A9WJKk3rcqM22itV91qw8qm27hUzHBJJAaxJx",
    "5Cz6YiAn9jffDZPa9WMWfu51rQqSyUzmVDtG9K1oHKQwZDyS",
    "5DSXNfw55Vvz3xvraDauVg89i95fwqtGTRcBRYMcTL3UVbAR",
    "5Ggbu8BXY1zx1WgFK3JV4aWyin1dGmbBuQhBQhkaogAqhVtH",
    "5GWCiyVzWZ7VnA7LxBsDRnxrtVDc65S5KKzTRzUs9WQVudze",
    "5GvYXgHPCHfuEMs3xj5oWdKyoGjrGKETkeK2TczobdMPQwoE",
    "5Gy2c3ikC4cofWh1VB6FUdogqiyEMcKKfcRhPo2CK94b9NGv",
    "5CPUBZaD5e74ScgXHaJkXjMgW3ZM9rkiJ8rgVK6n7eij8Y8F",
    "5Ggwm3ZNUoWmz8GLHCsRXcPrqXxDndaki8w895aXhGAPmt89",
    "5CyZH1SKbNqgWqmWjKEFctGWYd2t8Vv1qB9mmjoenRNnMMon",
    "5GCKd4Y8MRUyd3TYhxVkPRNNoWDhmPpdXyDnNsTPXuZe2ACt",
    "5E7YsWm8CF5UMtiP7dpnjoMpGAR1hTmKpAdyeod2zZgDu9Wi",
    "5GENbAYP2xuzdYVXRS8C9v8hdgCVfg4AzmHzenQeXmTZN7sr",
    "5HpqWi9V9twM36GXqbfH8dwnWfbrm8ocTXZJCjbiShYHwdFq",
    "5HBCuZTu4DGhX3nwA4heKzi3R17tgev1jaacmDAoU4wRxLD9",
    "5FkBtDYeJpMsBx5kAPdp4mpa6qGJeefdvZQMgd66y2mbLHSS",
    "5Cm5LKAWiZR7iDsSCXJ44z6eaK77MZTzyZ8YeduZ7guFdjMe",
    "5DvN5a96h2tkAFcBwQQCmmbztR1PJn8c58VZ6EFurhTVu84E",
    "5GssUt4voL1sJ4rQUob2NcGnBaYpyvw2z2h1DLSTAAeLkVrs",
    "5GW12q4yaMk3rHmyDULT57ppCrVbtmGcqQYSuwWHEyxp2p5R",
    "5C53wPxDsVeKr57VADzEaFQpbaMnHp4iNKCmqJhzi93yGtiZ",
    "5D2k489yN7CGgeGPQvcPuGrqEXBigvLx9JV5cJehB953ky11",
    "5EsZKESAziowLbjwu4brR3wRJdXacZTrCE8VtS5z6gGxEWXP",
    "5DqgrT1t7nXkEjrqWMkT48X5KANhNvXkvcj1siKBCLANmSpX",
    "5G3ZSJnCrGM8k9ebLZLxPxq2Vt4ZE9FGnAnCDojSGdk7m2bC",
    "5C5NFngV3hBsVVs6ndvft4b1E54WhC598MDHS3R8P6qhm3Eh",
    "5EPXU2Z7FZxAhXG1a5N5qJibd4XTW2zb6ewroAgGtTBXMpLF",
    "5HQoi28LWspnJvrHpAChZT7ZT3zbrYA3MzkD71RQYFnEFSkt",
    "5DtgC6ooPUhsF31neKSdLEuDHpoWTi8mGrJvEfZj7efdgd7g",
    "5CRuL642ojTTDdt3UsYyhMfQKzJh1dbu9p2C2ZLXDzeSWBQT",
    "5CJcNiUqyFLSkVxKA5EVAiycun5kbEKC2xbbBDrzHAk8RnZw",
    "5CzFaBb4btFh48yvFRFHZrXrcBs5QqXUKeVMRzdgLwwg1TrH",
    "5DFe29dguL5XMoRGfaceWFUq9J3T7uXTWA18pvgy1drWQzEF",
    "5FmjuTsBY44BeZ2vHWjhjuZzHrd6jTY3mgh98ackgkNFEvXg",
    "5CVaqERXXGvWxPcG2CwD4yx5G8ChruzTEkrWfgPT6tsot6Y8",
    "5GbWZewrmVzkDvAnAuEirQzAPemMTnqFjcq98frsZZvKwH7i",
    "5EJHD8TsswxVhwqaxfRVVTbcHTowuSg6Xpt9t6pU4ArBMVed",
    "5EvVUbCX7ere8LNfEfoABnugqWC1CvWczj2e2vaWT3Gbsshr",
    "5HB8S9C7eBLmkMATRcs2H4ndcuePKyVpT4tCsAUYSCThfF6T",
    "5Ci9mR7sCGydnUUXnQ78AcZwA4pZEa5hm9Ekz2YoAQ64Sy9B",
    "5Ge3R9mHqJqbY4BCsHmYeLQ9rjLMqjRxXPM8GGk1EaDpSxZ7",
    "5DcWUjRgiUcraQpw9GXM3JAXrgDZbLu6hkz9shQukhMEkmT7",
    "5CDDUyhFnYCc1zHyrtDUxFTUYuminbwywKagNmxfdDC7Kktr",
    "5FnF9mFDJVFQ7hCc73LnREwm8RQFxRfV472H55PtSiLoLYE5",
    "5E1fuSTUofPvgfAUVEF2WDDT6tw5gyKjfu6UfgfhxzdXP4nn",
    "5GgVkRTxuUKTbkfKBnYTuwCJDMs2LSUFcN1q28X3JLdZVDiw",
    "5CcnYQEEqYD51ymuqoXrDfCRo8v3wSfoLJW7dxaBHM5cqNUu",
    "5CewcrU9vPp8NG1qD9gF5HKRu76LQx7vz3QXa9dwsieTaYFm",
    "5C8MSPXgg2mDF1D1bAxYMvtaKpCgW5ozSueZ4Kj4xvyPsq84",
    "5FePDuSAGorfeG5cUZTNiTytBSrtcM9MV9yjYwfLzjvJF2vo",
    "5CUpssctcQ18ENfLR6f55uAqCGF8pNvzttfhd2qgF9tHERGb",
    "5CqgA6snBq2MJbnsvKjxVwG2SoZSH8UxWjtkJidaTjWaBPHs",
    "5CqgSxh9aPYvbW9NQZaTos35RHFnS4vVkeavmpzrsRpAXkm8",
    "5DhSX9iEPxAgrioV8ymSLWKc2rkVQKxtvnFV1tGp9NMkSNJH",
    "5EWUfFa5ExaxdBgFPNjcqbN8UVsmom4NtrYYA9uzhLLvCPAC",
    "5FcTfbBBoPte12o1xrfPwHf9jrvM9wZVyky87CJ25x6mSQeq",
    "5GHiou5D6MimQLKG87nBcvGV9RXmoFthx8idz8KT9Ub2H2cG",
    "5EHqmwSgtwHsFZGvnZZG2huxkBxZ1Z2EzJvgC2rP941CS6aZ",
    "5FhAxv2RT9q1SL2rJc1xM8WNa8Nnh5u7yNHaV7U6coqYHat8",
    "5GjEHDARpJQ4B37aGQQpzoTXEzwt4eYip8XYYJ6s9fDjPPuy",
    "5DPCXNXYpTC6cMXMfFDwN785tKySuTE91L3ePSSWq3qKsGf7",
    "5EWberLv2XGdi57tvEpbVH7Gu2XXJEEpzDKwXDybuzDS6ki3",
    "5Hj92k6WDCXYYAnWdaNcWqJUCoL7fFXAcenPHmUej2d6wL67",
    "5EgrGcikyF5m1Z7sU3Q9UA8SzhvvpYScK1QwssJv8iMh3hir",
    "5EkUvyA6sYME9wQTRwFbHvQeADy8ncLwaNMd63P8M4Wi1Hk2",
    "5H1jyFr1CMXyviYtg7dRgsFUAndNSY5Pa9yZxqaJ3TMH8Vuo",
    "5Ebn4kx87dBs6aVnigWfe2T26PsQHRAQ3rLCtmqUQQi7BwNh",
    "5FqQtoBUapQS7pnE94DtR35UjfPqF2yrAfELvRFkrJfeQtHi",
    "5G218zr5VDxgd5rYWgiR789BaTmZV8ZixAwTyzp3asQRXFd3",
    "5EygjDe4XwNd96pUEfhiMqn6Scd3bP7uohUKjovzmStKNNVT",
    "5Ge372KgW26xCdT7Q6MYGfJAeZVf1YuTb9mQkTWXDZoPqKGQ",
    "5HijQ72MtxEhGpS4397BoqdxwDW3RDaAJzwVqHstQRBQK6rJ",
    "5Cae8EHTSh6GBia3h5qKRmU8cbpQUgENUyKi9EHzFEzC3Abu",
    "5GgDkZWqBbAomUY3i1vCqk2Fm36LHP1PMq3wvS63GVL3XeHW",
    "5H47DKTeyD5rCugAyKiTQEv6Y8CrfMDncTtms4kq5KLpRezK",
    "5CqKdSP3ZYJKJqZcrijZnqMN2NqDDcw8pUWmkee1gtGxoFkD",
    "5DRdzc8ycF82ZMZUKWKgfr7Jd2i84M8EW4r6mposFavYkJ9X",
    "5HC6wD7CKrFrDjVKPDURPcsyYhdJzwrgrwuZpMc88jekK1yM",
    "5CDhk3XooyTJQtyLFbqMMpgDre4xmKxGpHoBM2y6S5Hcffmu",
    "5CaTzA89a5QStiFocW6qyjW3kUD73BdCbzerfTp2J68vebPd",
    "5E4RELMGfwYFNkTz9nVgWN7aJTFPepktH4sXWzRPVpMDRuiJ",
    "5H6U6MFphiKsdBD7Dktb1gAmqBv3zi3UHFBmYJ2DgM7dJeP9",
    "5Dkwp2boMaDVwU2ksDGCyMY7QigHxFbnoaERJEwdEGUR5Cmo",
    "5CPNAeKtsghuANthmt1rsc6xpUXCqpWtPot2d7TLoQE8NREk",
    "5DPBGB9572doX5WUoVX1456s8QPL92yAFusHLHxXHn5Qvh85",
    "5D7bnJMMzaJze5td19ZBonus1E4KAY7qTfWutbUJdn3HfSay",
    "5GbrS5HEchpSQT8yRJk4cxsqGE8ZiaBp45HsyUt9PDeYzE3e",
    "5E7VEvvNY2iWXJQrnehfku2mwtFKysLMcn3bv57oSVQuk3iB",
    "5GVr8DZJwYnot7woFQbtdhDcsnpu6rGVQFR7jBQGDBW2S9gM",
    "5EDAFXugKXQqcwe4pa6qJ3hNN3rrPN4KP3z3YKwLMTp1b8tC",
    "5Gxt6NtL6KJLy3eoij7bwe8TYvCcMMvivVgqmoAoLcDD3ZNJ",
    "5CeuQ3SnFP9rW4eLx28ewYVcMED8z4ESmchCENDiXYSQMM7h",
    "5FBzkQHjAtXqxnG8TXLCcp25t49JGN2SgpmyTuGd1u7Psefx",
    "5CV74erSLCXtCpLwXvUHVRgPt6U3ooaVPAAs1rZNshuvq4Ew",
    "5G7JU6F2ysWT4EJWdbcViRV238VEnwLRpEFZ6ZCsQ3PTv5Dz",
    "5HEXTP8B7gZxcZPrjmb8x9QB5dqPHqLU5xNsetxofSBq12Mt",
    "5D32soKHuUkTXfABH7LNjghs2on1fuEvxHcCDMgxGnrmYQxr",
    "5FLitzqojA5AgVwxkyRVxjTJNCbt7TNhL3ZVeFBjToJwZ94e",
    "5CnmBANztQGDKsqgYudrypop4AG5dzJBAuLm6rNJ9SghW2ip",
    "5CXgoSTGi1tLws8o3u6L8HkzVWVv3gPCjJx2hKXdgiXk9sNh",
    "5H1DKHmzeo9Z7n8vMeNN84VzVHCrwM3o5Vjh8CHBMoweAiqk",
    "5DUsFsNx3QsBhn5ruEcDkFD7p6JjVJC7PH3MZFW5TLGZ6oMP",
    "5GC4widQnDFw47bejKz1tCKsR4nVosPXT8ciqwqv2gnrmCvA",
    "5FqNDvuvFCGiqm5wafvXCshywe5FNvYkT8dZdtHDJasewCpe",
    "5CkWnuvNLAqpz14haxqAv7hPMsTq31ZRQqu27aEz83iapHkU",
    "5Hdj7p83btbFwNhcHz37J2PxeGPMGFVgeqviTM7NYzzv74eJ",
    "5CPvnMx6UPqnLfPWTVBvbzza1mbqQhMhYKx5jYhEp38amKZG",
    "5HdgojmCSeQ6yx1nKQ1y8WCQtucYvqmhWwpBnPhrkJT3QSxm",
    "5FjUSNvEhV6kNN8Q8fj2hFS3C16D7qgum848XFisUjPUWjFV",
    "5GGz3yzo2M6J2LKn4TcxZjvAebwX3eUwty5cBM5cxsUpzs3Z",
    "5GgobFwkVxCSoiupk3v4t6V2w6B9mNJ1GoTqmVH2WvVVw7rJ",
    "5GdmsZ3TRisezp7NR3Ht55iUrYPcruEvBdEigAZFiSS1ejVp",
    "5Eep2JUHBwwrUULjEeSvAtRXJBx9zZdx3q3Us9ZqoMGFWKda",
    "5FZasUziMnAHWUmCZbvyMbrQCSGTNjwDM72C9t5JfzKm6iLM",
    "5HTF4t6bGTtup8rWZ8Aw49V5aQcGrZDqU9z92UcAryJmdxmF",
    "5F1tWkXuEsCrEo3zdVs6is5TTZ8Re4PnWTbz9Fr3Ncr4fb1f",
    "5F9aCbMd3fjmyjTLmPHvUfg5oQxDp3yokRfdMF7qLrdYiown",
    "5EuybqxicgrvgGojoLsZard3Pfk7pbC7QMrNKGRNNpPyS1LN",
    "5G1pX7fFAaVNwwpw4q4rc14RGdT6jm3kpoiv5kogMhTvHU81",
    "5DqAjazeSxqFH46BZ1yiQfGk7yszcptnn28FzPFLwqWqHjTF",
    "5Ei4DkJeRcZSDuMXLPWPQHaKxhQrDJt6PPMSpMmQHpyfe4Ga",
    "5FLhfHLNb8KKEJQhZioy2jb9RrUnwHRicoyTN1mrHNmwCcox",
    "5HistoURSfKegPo5w2WxULU9C1YmBEJMipEMqbw5FA9NNhJp",
    "5CSg2YmXxaViZEiUhH1uz1iZwYACtLaM1F9DW2FgDMLWdk1o",
    "5DD6TyfQZxXEHEHKfgK53BFn7FL3VRU7ZP9uTvoJ46agrhmT",
    "5HE3cQV6Kf2Qv6DBPTTi7h7CzuKn2xn1FyqgoYWfjJhgbWXv",
    "5GzYm7EvaJeJvDjRpwYMbUU3dUMjWj58cr8usiyVuXa7P5nB",
    "5DZFrbom9mT72Gg5KLvHrZw6Z335PzMAGvDxZ3YPUsSDqAzY",
    "5GitX4gtNb8do1Ki539EBnwZVAgmFzKpYEENqAyTDr3xSXKN",
    "5D8H4gndaN938TVZmBeY3cSKcRzEPc15D9u5TeRZowktascS",
    "5CUStVzigiLc7pCYzuecEFsK79tRWFvc3EQtncYJUWvGTTrj",
    "5GTpCG74bD8dJ1SB8CRQGanKdweaiG6rDNuzfjNZ6ax7TfaR",
    "5EjStrjFUpcYzvMFc6MHoFafckJQuscs9uNLU3JMeXML1yAZ",
    "5DnfvZRu8wSNurBfotMEDi2vnrajsbSiZEEf2soGKHQWoEP3",
    "5HMYjF8foqtEnjtK1F5J8oChFwC8Z4m8bHmE1o6fmxEhvcyw",
    "5G9Z1xfBsARG3SqZwi1SXHVNwwv72fA2BHwFoVztm8nUnZW4",
    "5Ehx5wQhCaP3fnYtU2tmNbhJrMw92F2n8qHh48VV5pw2o933",
    "5GjT6qa61ZncQZT6a3dV8rEVU9A9jECaZMqc9NmZUZVKuShg",
    "5GZBauh1z3Y2SosZ5Zss1PaMNKpVfR8mj4rRpz1Q66iKrJmh",
    "5GxzZZvjP4pPUzLkdatd18btrwQfeMqezpEN5Re77Laqyogg",
    "5HRQGdueMm95E1qfzbJfQTuWMm2LZL8hMhoMVHV8PSA9Bu1N",
    "5HB6wRANTUJ5HaFpbJg26ckNpnbKC77EUtqMsadhqhxZUoDd",
    "5GuneTsAKixnPimSzxZHYUcyDBtZUzNKxsubiheJF7cBiqu9",
    "5DHx8m8XM8GELAva15EfmyRiS4rWeN7XXC6pFkS7LyTMbWak",
    "5GeeYEqcUiVKJii7iSbAwmBK6JQoTmtu9bp8wJuANJsuZ6xw",
    "5GGvdyJejNsvsVZ7Fd3r8HkDLeHiCNHkd17z5YbWWXJgtBzX",
    "5Fc8ve2A2yU9G7g24fUA8SUmfoW4uEz6orMMotFZmT1GNENy",
    "5E7MY9uF4n1TtwK5J5fzaDgkYUsrGRYuVa1QbjRNEKouD64Y",
    "5GayKsVk1ZV9A8zD7m4epPnMKgkHcxviKttZHwFVDqeVNhLw",
    "5CfS15wZDwPyECFtiXSB9DZQUpkm4uJjwb6mEGZXoBXBWJyq",
    "5HbHLG9dh9ns2hKFPQAwHzPUvVuPdXZ5kW6AqwT87y2vXWHE",
    "5FNriFBTmaMzUWjDy2pS2tdggoxHEuSctpe2PcMR7JrTv84p",
    "5Ew5ajrFy12tzcomK7HypRbASayutcqtsaLABPFSKKv4ngFY",
    "5E2bxaDxQrDighCwYmaSx5BK3muUVkVqkE2gA9Vuh5v323nV",
    "5CkELPMkJGr9fyGmGVvsjGtyJSb1stUNnGSmfdkcCCtQ3eNe",
    "5HTyN46jfQzCCs7uEDJcEBUDxSX7a8BqpoXfHhPXurBtjZkr",
    "5EezDLnBopejcoVpp3m4MGDFMELn579rmVd9f1M9oo1XJhiz",
    "5CVaJgofJGdJjS1axHJb7XaW9RXpenKYeFCvu7SXZ2Lz5m9F",
    "5GHXvhKSrVKm1v8G89cJcQMdASJMA773s1B92MBs2SV17Av3",
    "5CG7ujoFqBFqfYZGXntHPHX5ijYJjAt3cFzZhL6WGQrvkqqE",
    "5FLAkhCym71Ktie4wJWFJzRQVs7Usxzhjr7gUkSPgEFTgHP6",
    "5DPbBkLaHHM32pbk8kZibijdH1FHNHRBP5QmMo67766mRbam",
    "5CZdxGVFKoTqHyBBSWgBPCpkf9WgHQ41xaXYXCYxWt9Y1aEE",
    "5D2jTUiEYejg4opMr6WgRVD1RcQZaehtLjZ8GZHnLv5vsqLx",
    "5Exe5E2GW7zDij5pUp3YQUfsRAmBXu7moLajHX3NbZRyKGXr",
    "5F4oF2DS6kdT3bVJRWbEogvLoNdXzQN3Ecocy6TTG5K3otDr",
    "5EfToYvhvBXpEJyY3TnBg9zacrYrX8Nz57w63HLGzoFdkxFL",
    "5FeT5LbT5Yr1YCVuRrFecF1WA1g2n5X3usR2oAJNa3yxjUoe",
    "5CDehss7ZfXNkNCqwFk68Xgr1hGHqtL99ysayYBWE19hQBZ2",
    "5E6y43LXBLujrVYxu8xvGV4yDRTqiYrRpH5UHTbmfojiP1ys",
    "5DUAoc1iVGaMsJAK759Q5rxGpx3yesuw1RK9cDmshH3bSWLF",
    "5ELURtjpYcfRo7WthiZ6bRpgBdUzLFT27479KRAEHcLbZZAd",
    "5DCy27uWLVMXgvp3jrd71s73XY8LWPFLJWemeEzJqEKb2NS2",
    "5DS3BZQHawAEyZsMdvjrCm76MY4aA41fUAyCS1revnQdtop7",
    "5HWSV22YHcdFQk3E5KiRa44SpSy7EA7aWuEJ6VNNWQ8H2Jav",
    "5HEYo3YnqZAGieKZee25DHfEzMcWtDHivXLy4EyPL9uDCiSz",
    "5HikMznd7tCu8ZmfTRi9sdYiwhitM1uRwyVNc86ackgCSfvM",
    "5DPYuyxHvYDsH5aefcEJafgC5sGELqGwy94WtjbdygZnHXVb",
    "5HbdMZQNBWhvu1bXwN1epBQJm9k5vGUwuxkwPZHqDbeqsvrn",
    "5GLMsQCQdjqwmGa93Kqcg9BRfrvuGG9rTs8fx4x7Mxvz9jXC",
    "5FeBYwqv1pdQgmbU3rWdsq2ucQsRusLQPYTFobzeebsgAy77",
    "5GnBmqxN7TniMxB4f47oaj8q2n4hBmdDD98vmDmoM1h3zuX4",
    "5FbQ31gZjZCCvhUhmANW8d8X2bZsqTXTBHpfu3GLBn2kPoJL",
    "5EChmuVRLkEgLmi5rkGFcLU4ZABVzVBAXMWzJGkpFywWxsMB",
    "5FBnGGmVc5eesTMw8hLru4G9up3L2hkHgFUBtepkES6rpK9s",
    "5Furu9e4opsbAM1fy69u7z3ih238KaQYxcUcqdkRWKS2rdXU",
    "5EC3FHNMQeuvMafVvBpg8yDRDfaGJYrRKaNTENvsR4eyC1CW",
    "5DkkN6YqVkaygmJgW8T9KbUb32QtcNQNhwmvTjt3jcXqRNgS",
    "5HKBnfLpDQYEybM93NpRSFPExpyzwxHHFG5U9CZGoVM3oeFt",
    "5D7b1xcZCbt9t61aZun1fzdi7U1YWKtygzksKXTnKyX6irKK",
    "5Do85Hutg1vok1NHZKW8ZZaReCy2ffA5d523BnhXRoN3DgFA",
    "5ES8PtphNQsARBj4C7ZWxwbP41Mm1AYzMdrtakrVXoKmJK33",
    "5FmoS4a2uN4NjuWmyxKtVM63STeaJHB4JAuyZUSruQQ8Wq8n",
    "5F6uo8JPTuV8EzHdJx2qXjHKpiAQ63y9uhDn2YKJ9FEHH7b8",
    "5Hj7v1sGfCKLiLjAjzDtW5xBJ1Cv5JgBEjrLAEhjAWmjwysd",
    "5Hj7UPtCroVKnzQVXhawZQdMqkFfM1eck8U6XHQTSTNQ1FKa",
    "5D2dGcKYhcWqK25VqzyRjfZbU9cSSd8fE1TKHnT5N9PC9XYW",
    "5H13NoAixmhuZJCbPjqM3sgA8R8iG5gXf56g9RKQvgZzUzJa",
    "5GBwe728ibsgPxntPvSw77xJwSBBwX2gHQqSCCEUpCoH5TMd",
    "5EqCiT36FUUED6nGZDNkYRuERuGq8deRRVhD9xAzkoJgLqcp",
    "5H4KKTyD1XzxnisYHfw2c1oLRqiXyBkLTce6JJSor9RMmdeF",
    "5GHMmDLERATJEYofYuxdsoEgSVvQe55RN2rD9qfp1mkAcjpG",
    "5CZpRyUWkznLK5g1V6bSsh8bp9ZUrNRbnQQNKZr22W4MeUmS",
    "5EUbZHgcbaXCRGzWhniUNnZYn9usrStEDMvda4LPkUSS4k97",
    "5CaAe8aGWyNkpehXACGG2KbGsyAZBToixUdxXRHZc2wJjdRz",
    "5Fn2bzyvhMxiGgAeQuwSZRQBU9KFzmj6TbJSawefAV1ttABY",
    "5EcnPJqnhiqDEhzsj2DE2TKRnLMRLvniuYEuZpShJh4Eqin2",
    "5EqKjXmbqZGN53PxVPq2pDNzg51hf961Smf8QNTLstWZtLpr",
    "5H8sz828GKXCiEnkUpKPscuvtipYbizLHdLfvfneXMQTipzU",
    "5CMagPb92RML68Wfg6LEssvpEJcHKkFAMzyN5ABGgAh1mJWJ",
    "5DcuLLa4qQySVuQzewR6ZFrK9avVjNhToDDemVdNcq2LC1tY",
    "5DoLhNaLHbx3UbQY927mnX1XFe52Zn162zi1F8sGx19w5p6T",
    "5D9p7VBSUZfuh8Avbmw25Zzx5PgLYAV3emeaZQDwukKe1hmi",
    "5FHajFE6sL4pvzDF9eXNtj6hgqqtvo2RCs6uwXqU3GfT9jTA",
    "5CXLG3FexBG3fB8pMoebgSL9kuCoxeRJDpLG4d53hwGz2CbV",
    "5DCMq6Hy1LJETE9PRneNEvtwJQjiQZ8cBUWieCHisTQMTzXe",
    "5HmdoSmZnfAp1Xtd2RmeuAAhTUdQaHcQaFz9QDSkayXFrwTz",
    "5DDW7LAzvkEfeGAL2evK7XYVvnTGjq5vAAyS7Z2ayB29TK9K",
    "5H6fuFG4459GUZ1YRGczTLjc5G7hPUwAPf9L7MCkYrztKZrr",
    "5HomKRtAKonHfGourbczW4cXr5LrrqFR764mJqukdX4vTKoD",
    "5DRpTCMGeeVhR3FRhJxiSUZHofdPeUFXthUt6He6rBVfGoPh",
    "5GQa1AtvGqZmENdSLNoKGF1JbjN7s9LwDSiGuE1Cj6SzbAMP",
    "5F23kHmcb4T66aEMKQ4jUK6qfq2ry3oGmyiFiRWzrhypspfE",
    "5Fbf6NFvwod9jkDamdWn1buz3nHhATvtz4zBS3RKTWA1e4iT",
    "5FWnMe1SwukS89JiYmFBLsjGuUT1ZNMbDHnYYs3bU3RpQH44",
    "5DbuZGMLbj8fadzm7c3jqKNk3pSUCqd6Pk5EkMrKHfwNJhbE",
    "5EUeg2ELCP3iC9euA2HRzFrkncdqQBnsd8G3DfmMMpcyDLMk",
    "5Ejb3KtoYz1MyqPtjMz9hf6Ry5U1X2vKexXjsF3E2KiViaid",
    "5GWz9Sc7fzV7dRCcVqHWzyXLP6KTYeHy8p1obRhLLPMtBSZ8",
    "5GsvwRxus6V4BVJZ3EDyXuDf6zv8tWNYKsBmNBonoRnKTtNu",
    "5Gv9rT6vFK2svS9gpZwfSANhFkqctnqT5UPEhLi142XbwC89",
    "5HMwngMUtKb6RspeF4LhT2WJXbCmQCt7QirUMq4hHnzLtQch",
    "5DJ9qg3Z5yP5kH7mtFxLyw9uXdT2FuaVbsq47zxeT1uj1Tii",
    "5Fnpzk28FENYvn8FSegWuBFMCJ7wXUJAFemNLQXQsB97rKoU",
    "5GMx4D8uAgmLPgV17toBNPQHMnqXuzWyQ41LSaQi52cgYL73",
    "5HgF5SQgSrCfN1Czww7ZNvnhgk66vfMpDfyZtP3P1Cf1edfQ",
    "5DyoSgvDtifyEGJnfY7cXAU4GiL9CfZVP36LEQK6wQvWcQjU",
    "5GZJKRffiNKSEinEa7kfFnAi3n6yr5jyoc8okxEDj9mmQoSE",
    "5DPtgUDomNAjwQ2Xd2UVmAMGkcR99Nk68FVyd53R9pQhRkxu",
    "5EPDPkGTdk85hAb9tr87sMYy6mfG2zUNic9MiSQhkqYX36Tm",
    "5CSkxVnUhUzvtMttZGAAAMf6Lstauy9QEX5a4Dyi8t9kbnAp",
    "5HmAtDVBPJYnHUXBnkr9NquqyuFiqSQdjEkGXfvUqS1PsdF3",
    "5HYrDTUmtC78H141muXdjveEemHTGvaCWFf28YxXDSaVC5zA",
    "5DXTou2DUXweJyw7zkWPp9js57GZwJAGvsrQFLcqdadPQrf7",
    "5H8izj776T7s5vJSH4T1E8S8s22pH6rJqE4YBvrb1Kf8RHvd",
    "5DecygRnp2isFBL34fRXMBdqbPot3FvEQdCi5cjZHouKJ5C4",
    "5DjuSuAFoC3Q7KfXDN135vb6uNGaQfDhtyQ4ne38noEC7jUh",
    "5ETmzgK3razdffc7u7egjijQbBdodrErkzqqX7xyAq44zksM",
    "5HoyonQEX3RnoCGTijGMRzq6miXPTQWpufrvxEa1PjxLbRBM",
    "5D2dxEMjytyQGNPW2KJXb6FJyX7djNUQQSkFenAGctGzGiJv",
    "5HMdRLkd7sHzxssjySTbgpiNcQo7dEdQQ7NjX1Nq23XYT1YK",
    "5ECobJjzT6pDEDwWx3kmhbuVgmPgNUzUjWHGecbetmdmwHin",
    "5C8Xcxy5fKgPSBHKbg5NPHwAH9pmgGnedappb1RgzXjRkMbB",
    "5EZMPQ8gL2N72eVj56JtmPQ4UEWya5sWFd2KipstsoxPGgkx",
    "5GE4oTNzDxVWqgiZjBrvSHjBKtoYq1HgU3nUkPQzC6pVmm5n",
    "5Dkwi349BTtrFyAKAtYaEqDCJY6e1kKPEmivwSxXaAcoumEm",
    "5EsgfPnzJ3gKJK1XSs7UX2RiVrRYepa9VxZ82bfmY2DkWPPB",
    "5ERSoM19TBK3YQGyy132pfvUoztSn7ZYduSNYhKa5Hc5ygpx",
    "5Fpbh1fjjYHjNizuZmtQHfB541jeHehAzhAWGq1zGEnBr4Wm",
    "5DxvMCxAcfnpgDdbGGfTRDyf3NY2uvwCo9NVjgruvwZdoufQ",
    "5CaXeiFdTeXjbCjkhceUpJLzqMv7bHNbDyfmnHJJPcKopiUM",
    "5H6fHYXCwKuogo6SheJS476yke96oYo6HTy3KAJ77shm9Ub4",
    "5CJGx2M5oqkZoGdCSHdWainZGzC59WNfjM8fR8WktM5jwRDp",
    "5GLRVLrcVvKYiywiBVPgPv2p9LEoieCxNts6etR4vUrapFep",
    "5F9BgrxMCx34727X6me1YoKdVYGe8MCmaJZQcDBT9UkBSwfF",
    "5C4hyzoUe23JnTxmknDwnNfd2do3UXxThvgezVhJNyy7aFQv",
    "5C4hwnD4adH5YHtA18jxBtrLgsbXC6jALSJhwDu1R2WHoGmb",
    "5F2Tf6Eff1VhStydf6DsxYgzxFQZfqQ7K2SAghBjN21Pivp6",
    "5DZsiPxSWbif9S7jfcrRtmFpyK1PY2T8bp3CWjXUrJ9MZSnw",
    "5DhunAWciCrCHFTQDqvLLyVnCwR3XcsfoWvAkS4rZgDyR9h7",
    "5E2E8engiW6NJKx21Lp4C1uwah8CnjEGCo2MfHDvSk5UntKY",
    "5GCByUKTkvxaDXfQCBYRzLHsbBL15rVrFM1ZZw4XFNUy2XLF",
    "5GnenZ8LnM2T3t2BX1myuq3uufCRNBUkpedTNPQc34HS9DQh",
    "5Hh5gX9P22f2b6LZ8NvVT9Fo8XqnLAmciLxfXeioapXnf8Ku",
    "5CZfMBPvJX5twqqDfg1esyXhaNQ2Y7qLZAEgkgHGTwRubLKa",
    "5CvaAWz33ptDzDKWi7ncnw7QEqoWbeGCFw1tiBoM7UYTRNgj",
    "5DPr9xtuFfWLS4fukX8ZmfSCK3d2sRncgnNNNwDpbwDxinFc",
    "5Dw3F1HMRWLKovX7bHbMhoVG3io1rsj5yQxx5Q2sLZ91zi3m",
    "5FKvdHequjtCP1F8PDkf5FGrTczbfddzfTc5Ns9QaiKLXnw8",
    "5Gjy67mW63oZBtw2zrffH1ZFEjAzEHwmNvHtRUYcsU5GsYc6",
    "5Ct2bUTQXqdu6uRSuKAn5dkjdGBFrujqwhNyFcQksdceLFcx",
    "5HSww4yAGUoHmKyWVrdAAsJgnR6NhXwdmEeUJMPFnquVyYSY",
    "5EvLXu3uFfR2xQFeF4dQH6WWf5DnGVTMYXCYbYUEQRqt6s7B",
    "5H9eTvgigw2755PbqavFETQuYoKskBijHVZR3CQz58VQ46Nn",
    "5HNc3dYhzbxxezHQTng93DnNFaHA6FmiGF4ZkqHhxRpwLpbz",
    "5GKPZLjofqmthLbkK1QdfAEqAkqphuhqDGyixXJwMGJXMQzT",
    "5HT56JXiwoziTzFuE4MwiaYSAAtnvqBDfSEJeF3yFRfxLZub",
    "5Ek2iqARKwShWtUnmoptcbGb7XR47u5xKB86D7H3rDQNarr8",
    "5Gzo3i5yLfPA2AGhv2B98SHNry2AiG5XrZP84nn76a9HXYAj",
    "5FHeVysfURH9t1ybExfWvNzHGZoyonngA6Rh8wVgcMubWABe",
    "5HdoZddrJPUiQz2GiJ8WJRJqo41MU9yoHCMbH8eftTTe33HZ",
    "5EvWBCYc8NSvLzC4Lb6Bg82MLe3rao1SHV6oM7um7ahFfQpQ",
    "5HDxjuSAfyL5Nwv4rxnqEhXjxVNyWKGQYsu8wBaKezDv9nz1",
    "5H3KfsGB4ubpBgM5pFzRpSeL8DeE5R5fsCqcZ2wNCKia7sWo",
    "5HYKTsBgWk7EsYqW9g1PBtVPXUJkqU9m5UvAMMaGVRDpgTFY",
    "5HYH2Ni4sN6LgHNMMePnVu537bzcFhWShg1Nf5mutVufngn8",
    "5DFhE2DH88sw2nmgFEyQMbpjaT6yhfxiKC2YEdZ64wKkCBee",
    "5GEF4afXCgfa8chriz62dBUqZ7uJ3FgQombTUGp1ZcTANKi7",
    "5ECFnptHKJE3xpDqiMAdCqUg5RC7XaEPzXj8ZRD9FbtnJ99A",
    "5GRBWbpS8HuxZGT67SjR9PdJKXGiLhjsRxzKX1iSfg5XfMk8",
    "5DF1JZFiKqDfGfpZ7YKBJVTWJ14sPtKWy1DYGvERVpfFfeDj",
    "5C7bKcM7JWusXQkGA5nJTe43rgUMvsySGjxzmiH7b3g5vbKw",
    "5H46zKdryWxEuVadrAGpGkYnd88Y88FP2ihHxEbYUZTg8Wd8",
    "5ELC8f7tWmNtsmdSezik2oGz3RkLLmSNuiFnhayHKP3JgTXe",
    "5CqYQPx9eoed8samBJprSBLYcHBCv14hW5ayZjDMZvZRrk8Y",
    "5FRAiTgML86bCo45CEq4yhMDEHjGuREaXuGsTD8uyfA2bhbu",
    "5DEzjRrP9AddsAppdgndvJSQew5uuXxRtNeSzXsmMDdgMfDt",
    "5Ci62egd4LGG6jDu7zLXb9Vs8EL23rzhMVibqVMbCHoYjnLw",
    "5FHmgCpDWuMxFwd6UexCmEspVzGSfyokykptJNt7bDdyyxu8",
    "5CPNZFDCt4ajx55pxPLVcKWzVX6HeqXMRRvX3CKq7LUKNHRS",
    "5FL8ncQ9DrZiFV1smJpe4aTGjsgrhBegMwkwLRbCuK9skPb1",
    "5C8UvspCiP1QY8uSaGAJ11Munnx2paFPgR5fQaJENcsJygeC",
    "5EkVDBbFPej3ofy9JK3ezF2YePJrJwDC3hjiaE3tzexbHjpE",
    "5GYgnCNk1iBrEzHPUpJs2TyxcvQFdU6HEXUjSuUBhT3hKR7G",
    "5C5DV8NZTwJENeDeK4XM8hjxpcgbEjFguFQSKALBW9DNt9qT",
    "5EF3UJ18JRV5bv365cD7HEKz8yFiDpMZfyXy5yXojAutYqTP",
    "5HRDbxY5vDi29VaSPYybniZH2dDME1YqEfgUnErm4NgQaWbr",
    "5CwWPiitGMCbAtdrfXPVJvPHJjyh3eLmdAwgXSXrmbZec7zn",
    "5GTnRyNtYunSUxWjwvgDHYC8AHFsc1NaCk5UWDeDrNHEznUT",
    "5G98GkBjUvzsN2s339k7ckod1LvAWKbozbhAEc1ZSHLaNTXN",
    "5HQoDjUQkFVkHVfnhZw2ibkkY6fbyd2YZpyPct5vfpuHKPFW",
    "5CDsLoAYy8LMbCcHaXRd5v5aTHurbV3iX6inzTu8TxDtHt6x",
    "5GpbZeLzWnxCLEJeGdWHAzUTB5GrERDzayAUCBtbSVfZPhzL",
    "5EhcjZtbw4mpWi3CEycPDbFc28rtsJsaSnzQyicz4nWuq77m",
    "5G9CyYKELLpbdUbsaHwCCA2o1FvHrKU9koCWT7rVBisXebLC",
    "5Eposw9wKpfCBMUq6K5WEVNQ84JotxfM3C3qFzeVHR44x2vo",
    "5GZbjVvLmm25x3tQj2Za6Y4hHoWRgeDTaKfh38G3DqH1PRJK",
    "5HGtYatWaN8n43Y9NZmwUtiL6o3PBxbdfmqWABWhMY54AbYT",
    "5G4BuhEoycAE7DFPxBh4AGxF2ZvrxXcuFyBD16keLVDoE8uY",
    "5CFuHrTAjc2YKuZ34YbZDaWA5bBVW22HYYPxshSG2vcFKeD1",
    "5DoPhw6nEuAGGTtcxatLcdKSgJpiL1kYncMLGBhTVXf5oiRo",
    "5DPw3QgJyhVJLe2LN97pyVxxepgTA6T8wbjDKsC3ccBZCimD",
    "5D5A2RYnauuyjH2ifChcQRxuUVByZgHsGwprzPRMGpoMRtNU",
    "5DJLjmw2jLnzSVMaWLUez46CbkmyfFkocQzpXinZm2zjZa4U",
    "5GuyQnD59Fxsgp5PqmrG3sujwTFW16UEZ5BUptMEmiQJ53s9",
    "5Gk4k7LQtYYgb11j6AYLCFNd6bqbZQSB9qz8U5J8VqtqNL6v",
    "5DXNomUYrALjoV8sW9DVvMNqQhpN2hf3bbdEb5oQ8i5C5SDc",
    "5ELxFAW374o1W7NnyLEjsStmfLqqUcUsCQ86ZCe27TF7HDjE",
    "5CwG68qrK14hCp5fmQHtxssn2w9TNVuCvhA6hoxUjHDdExYX",
    "5F1TihreBVD8e5JUq5V8UZ9eQhiK7sQBtuzf82MFwRG1mUUJ",
    "5EkEXmVfe47kbSUWDy5F6YJYRpnTKeUkFxeSkwgdyspa2Srt",
    "5HaqFf9mJEynJvohXoujDFVo79VkiE6CQnbnAgJfwjgx7wn4",
    "5GmwxZU4jSPjXecPcT8KbbSkkGQxrWMwJ7Hsp9v8zPQLhJ6s",
    "5CUeY1SQm5TocWno65f6guxLGzPSWu6iiMtxNmdax7ogKtz2",
    "5D52iHbCiSd6ysc9y2pwAakheTcXi3upTssNxM5g8bC6bPNN",
    "5HBYRrVKBrkgr1ehWkygjxytqo6s4pukAjCpUPzHiPWc3Ery",
    "5GREurqmNBKQ5GyHoaoa1ow81z4P9RHjYEvj9EogNgYdJY3i",
    "5E5JhQmcnEwaTrHDupRMtEYzqzgA3jhnLgb6eNA8e2gHMxDr",
    "5DUupGch16GJZVPETJUWuFXeVmoTQu6fQyz5kQ9TrUrisEUz",
    "5EbikMFsFbzcyZDCKLqWR89ZpuLs1Y5oy95pre6Rn9jFvfAC",
    "5Evsu5oGHPQZtXk4JgJ3h3LDy7UthXdHZP7SNF1cLNw2cvnD",
    "5FUV48sEUeBuPd9kqGU2DidwEd6dzwFeKVudDZLqytjqZJj9",
    "5FqEn9G7tnQUijZPH4seZ4pR89UYAfXDX74yKEAvxLoBeK84",
    "5GsgNgurSePiXKsvZoL7WkpvANNWenYpNENjLFLGAdhWeMch",
    "5DcjKtY51q7GzPm8vMVc3Au9asVxeZfhkWiMr8FCBYeQaBmm",
    "5CXTJ68WKSH3Pi6Wk5QZWdPYo4J8gDrgThDgcXq1HzAizFvX",
    "5C5SSNybv9HTMrH9xupMWDrkpSe67ikSWzm7q1kr26G1nYWg",
    "5CfD1sNKeGWS2Fhu8MWNXkYRvuZTgqNToFRyJYZxTRdKzgzY",
    "5HR3pZWQEYmVuyQZ1Wq17xwcYnA9mzmbZHfAy3hz3G84wjq9",
    "5Dk43Bxix5HHZkK3MgRkS3y8EsYko3darWLbh7DgscBUPfME",
}

def _inactive_miners_for_element(
    rows: list[dict[str, float | int | str]],
    *,
    element_id: str,
    min_shards: int,
) -> list[dict[str, str | int]]:
    inactive_miners: list[dict[str, str | int]] = []
    for row in rows:
        try:
            if int(row.get("n_challenges", 0)) <= int(min_shards):
                continue
            if float(row.get("avg_score", 0.0) or 0.0) != 0.0:
                continue
            hotkey = str(row["hotkey"]).strip()
            commit_block = int(row["commit_block"])
        except (KeyError, TypeError, ValueError):
            continue
        if not hotkey:
            continue
        inactive_miners.append(
            {
                "hotkey": hotkey,
                "element_id": element_id,
                "commit_block": commit_block,
            }
        )
    return inactive_miners


def _top_rows(
    rows: list[dict[str, float | int | str]],
    *,
    min_samples: int,
    max_samples: int | None = None,
    top_k: int = 3,
    min_avg_score: float = 1e-12,
) -> list[dict[str, float | int | str]]:
    selected: list[dict[str, float | int | str]] = []
    for row in rows:
        n = int(row.get("n_challenges", 0))
        if n < min_samples:
            continue
        if max_samples is not None and n > max_samples:
            continue
        if float(row.get("avg_score", 0.0) or 0.0) <= min_avg_score:
            continue
        selected.append(row)
    selected.sort(
        key=lambda r: (
            -float(r["avg_score"]),
            -int(r["n_challenges"]),
            int(r.get("uid", 0)),
        )
    )
    return selected[: max(0, int(top_k))]


def _commit_block_for_hotkey(
    rows: list[dict[str, float | int | str]],
    hotkey: str | None,
) -> int | None:
    wanted_hotkey = str(hotkey or "").strip()
    if not wanted_hotkey:
        return None
    for row in rows:
        if str(row.get("hotkey") or "").strip() != wanted_hotkey:
            continue
        try:
            return int(row["commit_block"])
        except (KeyError, TypeError, ValueError):
            return None
    return None


def _ranked_private_rows(
    rows: list[dict[str, float | int | str]],
    *,
    min_samples: int,
    winner_uid: int | None = None,
    dedupe_coldkeys: bool = True,
    dedupe_image_digests: bool = True,
) -> list[dict[str, float | int | str]]:
    positive_rows = [
        row
        for row in rows
        if abs(float(row.get("avg_score", 0.0) or 0.0)) > 1e-12
    ]
    sorted_rows = _top_rows(
        positive_rows,
        min_samples=min_samples,
        top_k=len(positive_rows),
    )
    if winner_uid is not None:
        winner_idx = next(
            (
                idx
                for idx, row in enumerate(sorted_rows)
                if int(row.get("uid", -1)) == int(winner_uid)
            ),
            None,
        )
        if winner_idx is None:
            # Winner was routed to fallback/TARGET_UID or disqualified from eligible pool;
            # never fall back to awarding 80% to the top rejected provisional copycat.
            return []
        if winner_idx > 0:
            sorted_rows.insert(0, sorted_rows.pop(winner_idx))

    if any(row.get("tiebreak_rank") is not None for row in sorted_rows):
        ranked_first = sorted(
            [row for row in sorted_rows if row.get("tiebreak_rank") is not None],
            key=lambda r: int(r["tiebreak_rank"]),
        )
        unranked_rest = [row for row in sorted_rows if row.get("tiebreak_rank") is None]
        sorted_rows = ranked_first + unranked_rest

    enforce_non_empty_coldkey = dedupe_coldkeys and any(
        bool(str(r.get("coldkey") or "").strip()) for r in sorted_rows
    )
    selected_rows: list[dict[str, float | int | str]] = []
    seen_coldkeys: set[str] = set()
    seen_digests: set[str] = set()
    for row in sorted_rows:
        is_winner_row = winner_uid is not None and int(row.get("uid", -1)) == int(winner_uid)
        if not is_winner_row and row.get("tiebreak_clone"):
            continue
        coldkey = ""
        if dedupe_coldkeys:
            coldkey = str(row.get("coldkey") or "").strip()
            if enforce_non_empty_coldkey and not coldkey and not is_winner_row:
                continue
            if coldkey and coldkey in seen_coldkeys:
                continue
        digest = ""
        if dedupe_image_digests:
            digest = str(row.get("image_digest") or "").strip()
            if digest and digest in seen_digests:
                continue
        if dedupe_coldkeys and coldkey:
            seen_coldkeys.add(coldkey)
        if dedupe_image_digests and digest:
            seen_digests.add(digest)
        selected_rows.append(row)
        if len(selected_rows) >= len(PRIVATE_TRACK_RANKED_WEIGHT_SHARES):
            break

    ranked_rows: list[dict[str, float | int | str]] = []
    for idx, row in enumerate(selected_rows):
        ranked = dict(row)
        ranked["rank"] = idx + 1
        ranked["weight_share"] = PRIVATE_TRACK_RANKED_WEIGHT_SHARES[idx]
        ranked_rows.append(ranked)
    return ranked_rows


def _private_ranked_weight_allocations(
    rows: list[dict[str, float | int | str]],
    *,
    elem_weight: float,
    min_samples: int,
    winner_uid: int | None = None,
    dedupe_coldkeys: bool = True,
    dedupe_image_digests: bool = True,
) -> list[tuple[int, float, dict[str, float | int | str]]]:
    allocations: list[tuple[int, float, dict[str, float | int | str]]] = []
    for idx, row in enumerate(
        _ranked_private_rows(
            rows,
            min_samples=min_samples,
            winner_uid=winner_uid,
            dedupe_coldkeys=dedupe_coldkeys,
            dedupe_image_digests=dedupe_image_digests,
        )
    ):
        try:
            uid = int(row["uid"])
        except Exception:
            continue
        share = float(elem_weight) * PRIVATE_TRACK_RANKED_WEIGHT_SHARES[idx]
        allocations.append((uid, share, row))
    return allocations


@lru_cache(maxsize=1)
def get_validator_hotkey_ss58() -> str:
    settings = get_settings()
    wallet = bt.Wallet(
        name=settings.BITTENSOR_WALLET_COLD,
        hotkey=settings.BITTENSOR_WALLET_HOT,
    )
    return wallet.hotkey.ss58_address


async def set_weights_via_signer(wallet, uids: list[int], weights: list[float]) -> bool:
    settings = get_settings()
    netuid = settings.SCOREVISION_NETUID
    mechid = settings.SCOREVISION_MECHID
    signer_url = settings.SIGNER_URL

    loop = asyncio.get_running_loop()
    request_start = loop.time()
    try:
        logger.info("SETTING WEIGHTS uids=%s weights=%s", uids, weights)
        timeout = aiohttp.ClientTimeout(connect=2, total=300)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            resp = await sess.post(
                f"{signer_url}/set_weights",
                json={
                    "netuid": netuid,
                    "mechid": mechid,
                    "uids": uids,
                    "weights": weights,
                    "wait_for_inclusion": True,
                    "wait_for_finalization": True,
                },
            )
            try:
                data = await resp.json()
            except Exception:
                data = {"raw": await resp.text()}

            duration = loop.time() - request_start
            VALIDATOR_SIGNER_REQUEST_DURATION_SECONDS.set(duration)

            if resp.status == 200 and data.get("success"):
                return True

            body_txt = ""
            try:
                body_txt = data if isinstance(data, str) else (data.get("error") or data.get("raw") or "")
            except Exception:
                pass
            if "SettingWeightsTooFast" in str(body_txt):
                logger.warning("Signer returns SettingWeightsTooFast; weights likely set.")
                return True

            VALIDATOR_WEIGHT_FAIL_TOTAL.labels(stage="signer_http").inc()
            logger.warning("Signer error status=%s body=%s", resp.status, data)

    except aiohttp.ClientConnectorError as e:
        VALIDATOR_SIGNER_REQUEST_DURATION_SECONDS.set(loop.time() - request_start)
        logger.warning("Signer unreachable: %s", e)
        VALIDATOR_WEIGHT_FAIL_TOTAL.labels(stage="signer_connect").inc()
    except asyncio.TimeoutError:
        VALIDATOR_SIGNER_REQUEST_DURATION_SECONDS.set(loop.time() - request_start)
        logger.warning("Signer timed out")
        VALIDATOR_WEIGHT_FAIL_TOTAL.labels(stage="signer_timeout").inc()

    return False


async def load_manifest_for_block(block: int, *, path_manifest: Path | None = None) -> Manifest:
    settings = get_settings()
    if getattr(settings, "URL_MANIFEST", None):
        cache_dir = getattr(settings, "SCOREVISION_CACHE_DIR", None)
        return await load_manifest_from_public_index(
            settings.URL_MANIFEST,
            block_number=block,
            cache_dir=cache_dir,
        )
    if path_manifest is not None:
        return Manifest.load_yaml(path_manifest)
    p = (
        os.getenv("SCOREVISION_MANIFEST_PATH")
        or os.getenv("SV_MANIFEST_PATH")
        or os.getenv("SCOREVISION_VALIDATOR_MANIFEST_PATH")
    )
    if p:
        return Manifest.load_yaml(Path(p))
    return get_current_manifest(block_number=block)


def setup_signal_handler():
    def handler():
        logger.warning("Received shutdown signal, stopping weights loop...")
        shutdown_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s, f: handler())


async def commit_validator_on_start(netuid: int):
    settings = get_settings()
    r2_bucket_public_url = settings.SCOREVISION_PUBLIC_RESULTS_URL

    if os.getenv("SCOREVISION_COMMIT_VALIDATOR_ON_START", "1") in ("0", "false", "False"):
        return

    try:
        index_url = build_public_index_url_from_public_base(r2_bucket_public_url)

        if not index_url:
            logger.warning("[validator-commit] SCOREVISION_PUBLIC_RESULTS_URL is not set; skipping.")
            VALIDATOR_COMMIT_TOTAL.labels(result="no_index").inc()
            return

        bootstrap_ok = True
        try:
            await ensure_index_exists()
        except Exception as e:
            bootstrap_ok = False
            logger.warning("[validator-commit] ensure_index_exists failed: %s", e)

        force_bootstrap = os.getenv("VALIDATOR_BOOTSTRAP_COMMIT", "1") in ("1", "true", "True")
        if bootstrap_ok or force_bootstrap:
            wait_blocks = int(os.getenv("VALIDATOR_COMMIT_WAIT_BLOCKS", "100"))
            confirm_after = int(os.getenv("VALIDATOR_COMMIT_CONFIRM_AFTER", "3"))
            max_retries_env = os.getenv("VALIDATOR_COMMIT_MAX_RETRIES")
            max_retries = int(max_retries_env) if (max_retries_env and max_retries_env.isdigit()) else None

            same = await _already_committed_same_index(netuid, index_url)
            if same:
                logger.info("[validator-commit] Already published %s; skipping.", index_url)
                VALIDATOR_COMMIT_TOTAL.labels(result="already_published").inc()
            else:
                ok = await on_chain_commit_validator_retry(
                    index_url,
                    wait_blocks=wait_blocks,
                    confirm_after=confirm_after,
                    max_retries=max_retries,
                )
                if ok:
                    VALIDATOR_COMMIT_TOTAL.labels(result="committed").inc()
                else:
                    VALIDATOR_COMMIT_TOTAL.labels(result="error").inc()
        else:
            logger.warning("[validator-commit] Skipping commit; ensure_index_exists failed.")
            VALIDATOR_COMMIT_TOTAL.labels(result="no_index").inc()

    except Exception as e:
        logger.warning("[validator-commit] failed (non-fatal): %s", e)
        VALIDATOR_COMMIT_TOTAL.labels(result="error").inc()


async def weights_loop(
    tail: int = 28800,
    m_min: int = 25,
    tempo: int = 150,
    path_manifest: Path | None = None,
    commit_on_start: bool = False,
) -> None:
    settings = get_settings()
    netuid = settings.SCOREVISION_NETUID
    fallback_uid = settings.VALIDATOR_FALLBACK_UID
    tail_blocks_default = settings.VALIDATOR_TAIL_BLOCKS

    setup_signal_handler()
    if commit_on_start:
        await commit_validator_on_start(netuid)

    wallet = bt.Wallet(
        name=settings.BITTENSOR_WALLET_COLD,
        hotkey=settings.BITTENSOR_WALLET_HOT,
    )

    subtensor = None
    last_done = -1
    effective_tail = max(tail, tail_blocks_default)
    validator_hotkey_ss58 = get_validator_hotkey_ss58()
    central_validator_hotkey = (settings.SCOREVISION_CENTRAL_VALIDATOR_HOTKEY or "").strip()
    is_central_validator = bool(central_validator_hotkey) and validator_hotkey_ss58 == central_validator_hotkey
    if not is_central_validator:
        logger.info(
            "[weights] winners snapshots disabled for hotkey=%s (central=%s)",
            validator_hotkey_ss58,
            central_validator_hotkey or "<unset>",
        )

    blacklist_api = (
        BlacklistAPI(settings.BLACKLIST_API_URL, wallet.hotkey)
        if settings.BLACKLIST_API_URL
        else None
    )
    get_block_timeout = float(os.getenv("SV_GET_CURRENT_BLOCK_TIMEOUT_S", "12"))

    while not shutdown_event.is_set():
        try:
            blacklisted_hotkeys = await fetch_blacklisted_hotkeys(blacklist_api)
            if blacklisted_hotkeys:
                logger.info("[weights] loaded %d blacklisted hotkeys", len(blacklisted_hotkeys))
            compliance_failure_tuples = await fetch_compliance_failure_tuples()
            if compliance_failure_tuples:
                logger.info(
                    "[weights] loaded %d compliance failing tuple(s)",
                    len(compliance_failure_tuples),
                )

            if subtensor is None:
                subtensor = await get_subtensor()

            try:
                block = await asyncio.wait_for(
                    subtensor.get_current_block(),
                    timeout=get_block_timeout,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "[weights] get_current_block() timed out after %.1fs; resetting subtensor",
                    get_block_timeout,
                )
                VALIDATOR_LOOP_TOTAL.labels(outcome="subtensor_error").inc()
                reset_subtensor()
                subtensor = None
                await asyncio.sleep(2.0)
                continue
            except (KeyError, ConnectionError, RuntimeError) as err:
                logger.warning("[weights] get_current_block error (%s); resetting subtensor", err)
                VALIDATOR_LOOP_TOTAL.labels(outcome="subtensor_error").inc()
                reset_subtensor()
                subtensor = None
                await asyncio.sleep(2.0)
                continue
            VALIDATOR_BLOCK_HEIGHT.set(block)

            current_window_id = get_current_window_id(block, tempo=tempo)
            logger.info("[weights] current_window_id=%s (block=%d, tempo=%d)", current_window_id, block, tempo)

            if block % tempo != 0 or block <= last_done:
                try:
                    await asyncio.wait_for(subtensor.wait_for_block(), timeout=30.0)
                except asyncio.TimeoutError:
                    continue
                except (KeyError, ConnectionError, RuntimeError) as err:
                    logger.warning("wait_for_block error (%s); resetting subtensor", err)
                    VALIDATOR_LOOP_TOTAL.labels(outcome="subtensor_error").inc()
                    reset_subtensor()
                    subtensor = None
                    await asyncio.sleep(2.0)
                    continue
                continue

            iter_loop = asyncio.get_running_loop()
            iter_start = iter_loop.time()

            try:
                try:
                    manifest = await load_manifest_for_block(block, path_manifest=path_manifest)
                except Exception as e:
                    logger.warning("[weights] Failed to load manifest for block %d: %s", block, e)
                    CURRENT_WINNER.set(-1)
                    VALIDATOR_WINNER_SCORE.set(0.0)
                    VALIDATOR_LOOP_TOTAL.labels(outcome="manifest_error").inc()
                    last_done = block
                    try:
                        await asyncio.wait_for(subtensor.wait_for_block(), timeout=30.0)
                    except Exception:
                        pass
                    continue

                elements = extract_elements_from_manifest(manifest)
                if not elements:
                    logger.warning("[weights] Manifest has no elements for window_id=%s", getattr(manifest, "window_id", None))
                    CURRENT_WINNER.set(-1)
                    VALIDATOR_WINNER_SCORE.set(0.0)
                    VALIDATOR_LOOP_TOTAL.labels(outcome="no_elements").inc()
                    last_done = block
                    continue

                weights_by_uid: dict[int, float] = {}
                winners_by_element: dict[str, dict[str, str | None]] = {}
                inactive_miners_by_tuple: dict[
                    tuple[str, str, int], dict[str, str | int]
                ] = {}
                max_tail_used = effective_tail

                total_elem_weight = sum(max(0.0, w) for _eid, w, _ew, _t in elements)
                if total_elem_weight <= 0:
                    logger.warning("[weights] Element weights sum to 0 -> forcing fallback_uid=%d", fallback_uid)
                    weights_by_uid = {fallback_uid: 1.0}
                else:
                    private_min_samples = settings.PRIVATE_AUDIT_MIN_SAMPLES
                    public_min_samples = max(1, int(settings.SCOREVISION_PUBLIC_MIN_CHALLENGES or m_min))
                    public_eval_window_days = settings.SCOREVISION_PUBLIC_EVAL_WINDOW_DAYS
                    public_tail_blocks = days_to_blocks(public_eval_window_days) or effective_tail
                    elements = [(eid, max(0.0, float(w)), eval_window_days, track) for (eid, w, eval_window_days, track) in elements]
                    max_tail_used = 0

                    for element_id, elem_weight, eval_window_days, track in elements:
                        is_private = track == "private"
                        if is_private:
                            tail_from_eval = days_to_blocks(eval_window_days)
                            tail_for_element = tail_from_eval if tail_from_eval is not None else public_tail_blocks
                        else:
                            tail_for_element = public_tail_blocks
                        max_tail_used = max(max_tail_used, tail_for_element)
                        baseline_theta = None
                        tiebreak_profile = 3
                        first_block = None
                        try:
                            elem = manifest.get_element(id=element_id)
                            baseline_theta = getattr(elem, "baseline_theta", None) if elem is not None else None
                            tiebreak_profile = (
                                getattr(elem, "tiebreak_profile", 3) if elem is not None else 3
                            )
                            first_block = getattr(elem, "first_block", None) if elem is not None else None
                        except Exception:
                            baseline_theta = None
                            tiebreak_profile = 3
                            first_block = None

                        logger.info(
                            "[weights] element=%s track=%s eval_window_days=%s -> tail_blocks=%d",
                            element_id,
                            track or "open-source",
                            str(eval_window_days),
                            tail_for_element,
                        )

                        winner_uid = None
                        winner_meta = None

                        lane = "private" if is_private else "public"
                        min_samples = private_min_samples if is_private else public_min_samples
                        winner_uid, _winner_scores_by_uid, winner_meta, sample_rows_all = await get_winner_for_element(
                            element_id=element_id,
                            current_window_id=current_window_id,
                            tail=tail_for_element,
                            m_min=min_samples,
                            baseline_theta=baseline_theta,
                            tiebreak_profile=tiebreak_profile,
                            first_block=first_block,
                            blacklisted_hotkeys=blacklisted_hotkeys,
                            compliance_failure_tuples=None if is_private else compliance_failure_tuples,
                            validator_hotkey_ss58=validator_hotkey_ss58,
                            lane=lane,
                        )

                        for inactive_miner in _inactive_miners_for_element(
                            sample_rows_all,
                            element_id=element_id,
                            min_shards=(
                                PRIVATE_INACTIVE_MIN_SHARDS
                                if is_private
                                else PUBLIC_INACTIVE_MIN_SHARDS
                            ),
                        ):
                            inactive_key = (
                                str(inactive_miner["hotkey"]),
                                str(inactive_miner["element_id"]),
                                int(inactive_miner["commit_block"]),
                            )
                            inactive_miners_by_tuple[inactive_key] = inactive_miner

                        if winner_uid is None:
                            logger.warning("[weights] No winner for element_id=%s", element_id)
                            continue

                        private_ranked_rows: list[dict[str, float | int | str]] = []
                        if is_private:
                            ranked_allocations = _private_ranked_weight_allocations(
                                sample_rows_all,
                                elem_weight=float(elem_weight),
                                min_samples=min_samples,
                                winner_uid=winner_uid,
                            )
                            private_ranked_rows = [row for _uid, _share, row in ranked_allocations]
                            if ranked_allocations:
                                for ranked_uid, ranked_share, ranked_row in ranked_allocations:
                                    weights_by_uid[ranked_uid] = weights_by_uid.get(ranked_uid, 0.0) + ranked_share
                                    logger.info(
                                        "[weights] Private element=%s rank=%d uid=%d elem_weight=%.6f rank_share=%.2f share=%.6f",
                                        element_id,
                                        int(ranked_row["rank"]),
                                        ranked_uid,
                                        elem_weight,
                                        float(ranked_row["weight_share"]),
                                        ranked_share,
                                    )
                            else:
                                share = float(elem_weight)
                                weights_by_uid[winner_uid] = weights_by_uid.get(winner_uid, 0.0) + share
                                logger.warning(
                                    "[weights] Private element=%s has no ranked eligible rows; assigning full elem_weight=%.6f to winner_uid=%d",
                                    element_id,
                                    elem_weight,
                                    winner_uid,
                                )
                        else:
                            share = float(elem_weight)
                            weights_by_uid[winner_uid] = weights_by_uid.get(winner_uid, 0.0) + share
                            logger.info(
                                "[weights] Element=%s winner_uid=%d elem_weight=%.6f share=%.6f",
                                element_id,
                                winner_uid,
                                elem_weight,
                                share,
                            )
                        if (winner_meta and winner_meta.get("hotkey")) or private_ranked_rows:
                            top_3_official = _top_rows(
                                sample_rows_all,
                                min_samples=min_samples,
                                top_k=3,
                            )
                            top_3_watchlist = _top_rows(
                                sample_rows_all,
                                min_samples=20,
                                max_samples=29,
                                top_k=3,
                            )
                            if is_private and private_ranked_rows:
                                snapshot_winner_hotkey = str(private_ranked_rows[0].get("hotkey") or "").strip()
                                snapshot_chute_id = None
                                snapshot_slug = None
                                if winner_meta and winner_meta.get("hotkey") == snapshot_winner_hotkey:
                                    snapshot_chute_id = winner_meta.get("chute_id")
                                    snapshot_slug = winner_meta.get("slug")
                            else:
                                snapshot_winner_hotkey = winner_meta.get("hotkey") if winner_meta else None
                                snapshot_chute_id = winner_meta.get("chute_id") if winner_meta else None
                                snapshot_slug = winner_meta.get("slug") if winner_meta else None
                            snapshot_commit_block = _commit_block_for_hotkey(
                                sample_rows_all,
                                snapshot_winner_hotkey,
                            )
                            winner_entry = {
                                "winner_hotkey": snapshot_winner_hotkey,
                                "winner_commit_block": snapshot_commit_block,
                                "chute_id": snapshot_chute_id,
                                "slug": snapshot_slug,
                                "top_3_official": top_3_official,
                                "top_3_watchlist": top_3_watchlist,
                            }
                            if is_private:
                                for idx in range(len(PRIVATE_TRACK_RANKED_WEIGHT_SHARES)):
                                    winner_entry[f"winner_{idx + 1}"] = (
                                        private_ranked_rows[idx] if idx < len(private_ranked_rows) else None
                                    )
                            winners_by_element[element_id] = winner_entry

                if blacklisted_hotkeys:
                    try:
                        meta = await subtensor.metagraph(netuid, mechid=settings.SCOREVISION_MECHID)
                        uid_to_hk = {i: hk for i, hk in enumerate(meta.hotkeys)}
                        for uid in list(weights_by_uid.keys()):
                            hk = uid_to_hk.get(uid)
                            if hk and hk in blacklisted_hotkeys:
                                logger.info("[weights] Removing blacklisted uid=%d", uid)
                                weights_by_uid.pop(uid, None)
                    except Exception as e:
                        logger.warning("[weights] Failed to apply blacklist: %s", e)

                if not weights_by_uid:
                    logger.warning("[weights] No winners found for window_id=%s", current_window_id)
                    CURRENT_WINNER.set(-1)
                    VALIDATOR_WINNER_SCORE.set(0.0)
                    VALIDATOR_LOOP_TOTAL.labels(outcome="no_uids").inc()
                    last_done = block
                    continue

                total_weight = sum(weights_by_uid.values())
                if not math.isclose(total_weight, 1.0, rel_tol=1e-6, abs_tol=1e-6):
                    if total_weight > 1.0:
                        logger.warning("[weights] Total weights %.6f > 1.0; normalizing", total_weight)
                        scale = 1.0 / total_weight
                        for uid in list(weights_by_uid.keys()):
                            weights_by_uid[uid] *= scale
                    else:
                        missing = 1.0 - total_weight
                        weights_by_uid[fallback_uid] = weights_by_uid.get(fallback_uid, 0.0) + missing
                        logger.info("[weights] Total weights %.6f < 1.0; adding fallback", total_weight)

                uids = sorted(weights_by_uid.keys())
                weights = [weights_by_uid[uid] for uid in uids]

                logger.info(
                    "[weights] Final weights for window_id=%s: %s",
                    current_window_id,
                    ", ".join(f"uid={u}: w={w:.6f}" for u, w in zip(uids, weights)),
                )

                ok = await set_weights_via_signer(wallet, uids, weights)
                if ok:
                    LASTSET_GAUGE.set(time.time())
                    VALIDATOR_LOOP_TOTAL.labels(outcome="success").inc()
                    VALIDATOR_LAST_BLOCK_SUCCESS.set(block)
                    logger.info("set_weights OK at block %d", block)
                    timeout_s = float(os.getenv("SV_R2_TIMEOUT_S", "60"))
                    if is_central_validator:
                        if winners_by_element:
                            payload = {
                                "block": block,
                                "window_id": current_window_id,
                                "netuid": settings.SCOREVISION_NETUID,
                                "mechid": settings.SCOREVISION_MECHID,
                                "winners": winners_by_element,
                            }
                            try:
                                key = await asyncio.wait_for(put_winners_snapshot(block, payload), timeout=timeout_s)
                                logger.info("[weights] winners snapshot stored: %s", key)
                            except asyncio.TimeoutError:
                                logger.warning("[weights] winners snapshot timed out")
                            except Exception as e:
                                logger.warning("[weights] winners snapshot failed: %s", e)

                        inactive_miners = [
                            inactive_miners_by_tuple[key]
                            for key in sorted(inactive_miners_by_tuple)
                        ]
                        try:
                            key = await asyncio.wait_for(
                                put_inactive_miners(inactive_miners),
                                timeout=timeout_s,
                            )
                            logger.info(
                                "[weights] inactive miners stored: %s (count=%d)",
                                key,
                                len(inactive_miners),
                            )
                        except asyncio.TimeoutError:
                            logger.warning("[weights] inactive miners upload timed out")
                        except Exception as e:
                            logger.warning("[weights] inactive miners upload failed: %s", e)
                else:
                    logger.warning("set_weights failed at block %d", block)
                    VALIDATOR_LOOP_TOTAL.labels(outcome="set_weights_failed").inc()
                    CURRENT_WINNER.set(-1)
                    VALIDATOR_WINNER_SCORE.set(0.0)

                try:
                    sz = sum(f.stat().st_size for f in CACHE_DIR.glob("*.jsonl") if f.is_file())
                    CACHE_FILES.set(len(list(CACHE_DIR.glob("*.jsonl"))))
                    VALIDATOR_CACHE_BYTES.set(sz)
                except Exception:
                    pass

                try:
                    prune_tail = max(max_tail_used, effective_tail)
                    await asyncio.to_thread(prune_sv, prune_tail)
                except Exception as e:
                    logger.warning("Cache prune failed: %s", e)

                gc.collect()
                last_done = block

            except asyncio.CancelledError:
                raise
            except Exception as e:
                traceback.print_exc()
                logger.warning("Weights loop error: %s", e)
                VALIDATOR_LOOP_TOTAL.labels(outcome="error").inc()
                subtensor = None
                reset_subtensor()
                try:
                    await asyncio.wait_for(shutdown_event.wait(), timeout=5.0)
                    break
                except asyncio.TimeoutError:
                    continue
            finally:
                duration = asyncio.get_running_loop().time() - iter_start
                VALIDATOR_LAST_LOOP_DURATION_SECONDS.set(duration)

        except asyncio.CancelledError:
            break
        except Exception as e:
            traceback.print_exc()
            logger.warning("Weights loop error: %s", e)
            VALIDATOR_LOOP_TOTAL.labels(outcome="error").inc()
            subtensor = None
            reset_subtensor()
            try:
                await asyncio.wait_for(shutdown_event.wait(), timeout=5.0)
                break
            except asyncio.TimeoutError:
                continue

    logger.info("Weights loop shutting down gracefully...")
