# pylint: disable=logging-format-interpolation
# pylint: disable=logging-not-lazy
"""
Handle AWG input and output.
"""

from __future__ import annotations
import logging
import pickle
from time import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple, List, Union
from pathlib import Path
import sys
import ctypes as ct

import yaml
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from termcolor import colored

from qupyt.set_up import get_seq_dir
from qupyt.pulse_sequences.SequenceDesigner import (
    PulseSequenceYaml,
    PulseBlasterSequence,
)
from pulsestreamer import PulseStreamer
from pulsestreamer import findPulseStreamers
from pulsestreamer import TriggerStart, TriggerRearm
from pulsestreamer import Sequence, OutputState
from qupyt.hardware.visa_handler import VisaObject
from qupyt import set_up
from qupyt.mixins import ConfigurationMixin, UpdateConfigurationType, PulseSequenceError

try:
    import qupyt.hardware.wrappers.spinapi_adapted as spapi
except (ImportError, NameError):
    spapi = None
    logging.warning(
        "Could not load spinapi library".ljust(65, ".")
        + "[failed]\nIf you are not using a Pulse Streamer you do not need this!"
    )


class SynchroniserFactory:
    """
    Synchroniser Factory responsible for creating and returning an instance of the
    requested synchroniser. All synchronisers created from this factory will adhere to
    an interface specified in :class:`Synchroniser`. This ensures, that all synchronisers
    can be used interchangeably in the measurement code.

    Methods:
        - :meth:`create_synchroniser`: This method creates the appropriate synchroniser
          instance and configures it. **Note for non programmers**: create_synchroniser
          is a static method. This means you don't have to create a class
          instance to call it.

    Example:
        >>> cam = SynchroniserFactory.create_synchroniser('TekAWG', {'address': 'TCPIP::ipaddress::INSTR'}, {'LASER': 1, 'READ': 2})
    """

    @staticmethod
    def create_synchroniser(
        sync_type: str, configuration: Dict[str, Any], channel_mapping: Dict[str, Any]
    ) -> Synchroniser:
        """
        :param sync_type: Synchroniser model identifier e.g. 'TekAWG'.
         Current models include: SwabInstPS, TekAWG, MockSynchroniser, PulseBlaster.
        :type sync_type: string
        :param configuration: configuration parameters for the synchroniser.
         Provided parameters need to match those available for the synchroniser.
         Please check the specific synchronisers for more information.
        :type configuration: dict
        :param channel_mapping: Matches channel descriptors to ports on the device.
        :type channel_mapping: dict
        :return: Instance of the requested synchroniser.
        :rtype: Synchroniser
        :raises ValueError:
        """
        if sync_type == "SwabInstPS":
            return PStreamer(configuration, channel_mapping)
        if sync_type == "TekAWG":
            return AWGenerator(configuration, channel_mapping)
        if sync_type == "MockSynchroniser":
            return MockGenerator(configuration, channel_mapping)
        if sync_type == "PulseBlaster":
            return PulseBlaster(configuration, channel_mapping)
        raise ValueError(f"Unknown synchroniser type {sync_type}")


class Synchroniser(ABC, ConfigurationMixin):
    """Abstract Base Class for all synchronisers. All synchronisers implemented in QuPyt
    should inherit from this class. This helps ensure compliance with the
    synchroniser API.

    Synchronisers handle the interplay of all other devices during
    one measurement step. To do this they need a pulse sequence they are
    supposed to play during the measurement. This pulse sequence is read
    from a yaml file from its default location
    (~/.qupyt/sequences/sequence.yaml). The specifics of how a pulse sequence
    is played depends on the synchroniser (Tektronix AWG, PulseStreamer, ...)
    and have to be dealt with in the implementation of this class for the
    synchroniser in question.

    **Note**: The attributes listed below are never explicitly set by the user.
    Please use the ``configuration`` constructor argument to configure the sensor.

    Arguments:
        - **configuration** (dict): Configuration dictionary. Keys will be used
          to select setter methods from an attribute map dicionary to set
          associated values.

          Possible configuration values:
            - **address** (str): Address used to open a connection to the device.
              For VISA devices this could for example be: "TCPIP::<idaddress>::INSTR".

          Concrete sensor classes may have additional configuration values.
    """

    attribute_map: UpdateConfigurationType

    def __init__(self) -> None:
        self.address: str
        self.attribute_map = {
            "address": self._set_address,
        }

    def _set_address(self, address: str) -> None:
        self.address = address

    @abstractmethod
    def load_sequence(self) -> None:
        """
        Load the YAML formatted pulse sequence from its default location
        (see above), and parse it to the specifics of the synchroniser. Finally
        it uploads the instructions to the hardware.
        """

    @abstractmethod
    def run(self) -> None:
        """
        Activates all output channels on the devices and starts playing.
        This command does not yet start the measurement sequence. Sometimes
        this step is needed to avoid slow ramp up times and undesired pulses
        some synchronisers emit when they first start.
        For some sychronisers this step is unecessary. However, it still needs
        to be implemented for compatibility reasons.
        """

    @abstractmethod
    def open(self) -> None:
        """
        Establishes the connection to the :class:`Synchroniser` and
        runs configuration.
        """

    @abstractmethod
    def trigger(self) -> None:
        """
        Sends a command to the synchroniser to play the measurement sequence
        once. Note that this may include however many readouts or repetitions
        as desired per measurement burst.
        """

    @abstractmethod
    def stop(self) -> None:
        """
        Deactivates all outputs of the synchroniser. An stops the
        execution of the pulse sequence.
        """

    @abstractmethod
    def close(self) -> None:
        """
        Closes the connection to the synchroniser.
        """


class AWGenerator(VisaObject, Synchroniser):
    """
    Synchroniser implementation for the Tektronix AWG 5000 series.
    """

    def __init__(
        self, configuration: Dict[str, Any], channel_mapping: Dict[str, Any]
    ) -> None:
        self.device_type: str = "TekAWG"
        self.samprate: float = 5e9
        self.channel_mapping = channel_mapping
        self.flag_channels = self._extract_flags(channel_mapping)

        self.wavenames: list[str]
        self.seqrepeats: list[int]
        self.waveform_block: np.ndarray
        self.analog_amplitude: float = 1.0
        self.marker_amplitude: float = 1.75
        self.dac_resolution: int = 12
        self.channels: list[int] = [1, 2]
        self.marker_channels: list[int] = [1, 2, 3, 4]

        Synchroniser.__init__(self)
        self.attribute_map["device_type"] = self._set_device_type
        self.attribute_map["sampling_rate"] = self._set_sampling_rate_attribute
        self.attribute_map["channels"] = self._set_channels_attribute
        if configuration is not None:
            self._update_from_configuration(configuration)
        VisaObject.__init__(self, self.address, self.device_type)
        self.instance.timeout = 20000

    def _extract_flags(self, channel_mapping: Dict[str, Union[int, str]]) -> list[str]:
        return [
            channel_value
            for channel_value in channel_mapping.values()
            if not isinstance(channel_value, int)
        ]

    def open(self) -> None:
        self._configure()

    def close(self) -> None:
        """Passing"""

    def run(self) -> None:
        self.instance.write("awgcontrol:run:immediate")
        logging.info("Turned on AWG output to RUN immediate".ljust(
            65, ".") + "[done]")
        self.opc_wait()

    def stop(self) -> None:
        self.instance.write("awgcontrol:stop:immediate")
        logging.info("Turned on AWG output to STOP immediate".ljust(
            65, ".") + "[done]")
        self.opc_wait()

    def trigger(self) -> None:
        self.instance.write("trigger:immediate atrigger")
        logging.info("Sent trigger to AWG".ljust(65, ".") + "[done]")

    def load_sequence(self) -> None:
        self.stop()
        self._clear_awg()
        sequence_translator = PulseSequenceYaml(
            self.channel_mapping, self.channels, samprate=self.samprate
        )
        sequence_translator.translate_yaml_to_numeric_instructions()
        self._load_sequence_block(get_seq_dir() / "sequence.npz")
        self._upload_waveforms()
        self._sequence("autoseq", nongatereps=1)
        logging.info(
            "Loaded and sequenced current pulse sequence".ljust(
                65, ".") + "[done]"
        )
        self.opc_wait()

    def _configure(self) -> None:
        self._set_sampling_rate()
        for channel in self.channels:
            self._set_daq_resolution(channel, self.dac_resolution)
            self._set_analog_amplitude(channel, self.analog_amplitude)
            self._set_output_on(channel)
            for marker in self.marker_channels:
                self._set_marker_amplitude(
                    channel, marker, self.marker_amplitude)
        print("Configuring AWG".ljust(65, ".") + colored(" [done]", "green"))

    def _upload_waveform(self, wavename: str, waveform: np.ndarray) -> None:
        self.instance.write('wlist:waveform:delete "' + wavename + '"')
        self.instance.write(
            'wlist:waveform:new "' + wavename +
            '",' + str(waveform.shape[1]) + ",real"
        )
        self.instance.write_binary_values(
            'wlist:waveform:data "' + wavename + '",', waveform[0, :]
        )
        self.instance.write_binary_values(
            'wlist:waveform:marker:data "' + wavename + '",',
            waveform.astype(np.uint8)[1, :],
            datatype="B",
        )
        logging.info(f"Uploaded waveform {wavename}".ljust(65, ".") + "[done]")
        self.opc_wait()

    def _sequence(self, seqname: str, nongatereps: int = 1) -> None:
        print("Setting up sequencer".ljust(65, "."), end="")
        for channel in self.channels:
            self.instance.write(f'slist:sequence:delete "sub_{channel}"')
            self.instance.write(
                f'slist:sequence:new "sub_{channel}",{len(self.wavenames)},1'
            )
            self.instance.write(
                f'slist:sequence:event:jtiming "sub_{channel}" immediate'
            )
            for i, wavename in enumerate(self.wavenames):
                self.instance.write(
                    f'slist:sequence:step{i+1}:rcount "sub_{channel}",{self.seqrepeats[i]}'
                )
                self.instance.write(
                    f'slist:sequence:step{i+1}:tasset1:waveform "sub_{channel}","{wavename}_{channel}"'
                )

                for flag_channel in self.flag_channels:
                    if flag_channel in self.flag_values[wavename]:
                        self.instance.write(
                            f'slist:sequence:step{i+1}:tflag1:{flag_channel}flag "sub_{channel}",HIGH'
                        )
                    else:
                        self.instance.write(
                            f'slist:sequence:step{i+1}:tflag1:{flag_channel}flag "sub_{channel}",LOW'
                        )

            self.instance.write(f'slist:sequence:delete "{seqname}_{channel}"')
            self.instance.write(
                f'slist:sequence:new "{seqname}_{channel}",2,1')
            self.instance.write(
                f'slist:sequence:step2:goto "{seqname}_{channel}",first'
            )
            self.instance.write(
                f'slist:sequence:event:jtiming "{seqname}_{channel}" immediate'
            )

            # for gating pulse
            self.instance.write(
                f'slist:sequence:step1:goto "{seqname}_{channel}", first'
            )
            self.instance.write(
                f'slist:sequence:step1:ejinput "{seqname}_{channel}", ATR'
            )
            self.instance.write(
                f'slist:sequence:step1:ejump "{seqname}_{channel}", 2'
            )
            self.instance.write(
                f'slist:sequence:step1:tasset1:waveform "{seqname}_{channel}","{self.wavenames[0]}_{channel}"'
            )

            # for actual seq
            self.instance.write(
                f'slist:sequence:step2:rcount "{seqname}_{channel}", {nongatereps}'
            )
            self.instance.write(
                f'slist:sequence:step2:tasset1:sequence "{seqname}_{channel}","sub_{channel}"'
            )

            self.instance.write(
                f'source{channel}:casset:sequence "{seqname}_{channel}",1'
            )
        self.opc_wait()
        print(colored(" [done]", "green"))

    def _load_sequence_block(self, seqname: Path) -> None:
        block = np.load(seqname)
        self.waveform_block = block["arr_0"]
        self.seqrepeats = list(block["arr_1"])
        self.wavenames = list(block["arr_2"])
        self.flag_values = pickle.loads(block["arr_5"])
        logging.info("loaded wave sequence from file".ljust(
            65, ".") + f"{seqname}")

    def _clear_awg(self) -> None:
        self.instance.write("slist:sequence:delete all")
        self.instance.write("wlist:waveform:delete all")
        logging.info("Clear all AWG slist and wlist".ljust(65, ".") + "[done]")
        self.opc_wait()

    def _upload_waveforms(self) -> None:
        time_1 = time()
        sorted_wavenames = sorted(set(self.wavenames))
        for i, wavename in tqdm(
            enumerate(sorted_wavenames),
            total=len(sorted_wavenames),
            ascii=True,
            desc="uploading waveforms",
        ):
            for channel_index, channel in enumerate(self.channels):
                self._upload_waveform(
                    f"{wavename}_{channel}",
                    self.waveform_block[i, channel_index *
                                        2: (channel_index * 2) + 2],
                )
                self.opc_wait()
        logging.info(
            f"Uploaded Tektronix AWG waveforms in {time() - time_1} seconds".ljust(
                65, "."
            )
            + "[done]"
        )

    def _set_output_on(self, channel: int) -> None:
        self.instance.write(f"outp{channel} on")
        logging.info(f"Set channel{channel} output to on".ljust(
            65, ".") + "[done]")

    def _set_daq_resolution(self, channel: int, dac_resolution: int) -> None:
        self.instance.write(f"source{channel}:dac:resolution {dac_resolution}")
        logging.info(
            f"Set AWG channel{channel} resolution to bit".ljust(65, ".")
            + "{dac_resolution}"
        )

    def _set_sampling_rate(self) -> None:
        self.instance.write(f"source:frequency {self.samprate}")
        logging.info("AWG sampling rate".ljust(65, ".") + f"{self.samprate}")
        self.opc_wait()

    def _set_marker_amplitude(
        self, channel: int, marker: int, voltage: float = 1.75
    ) -> None:
        self.instance.write(
            f"SOURCE{channel}:MARKER{marker}:VOLTAGE:LEVEL:IMMEDIATE:HIGH {voltage}"
        )
        self.opc_wait()
        logging.info(
            f"Set AWG channel{channel} marker{marker} to / V".ljust(65, ".")
            + f"{voltage}"
        )

    def _set_analog_amplitude(self, channel: int, amplitude: float = 1.0) -> None:
        # amplitude is given in fractions of the max amplitude.
        self.instance.write(
            f"source{channel}:voltage:level:immediate:amplitude {amplitude}"
        )
        self.opc_wait()
        logging.info(
            f"Set AWG channel{channel} analog amplitude to".ljust(65, ".")
            + f"{amplitude}"
        )

    def _set_device_type(self, device_type: str) -> None:
        self.device_type = device_type

    def _set_sampling_rate_attribute(self, sampling_rate: float) -> None:
        self.samprate = sampling_rate

    def _set_channels_attribute(self, channels: list[int]) -> None:
        self.channels = channels

    def plot_waveform(self, wavename: str) -> None:
        """
        Convenience function to query and plot the values that were previously
        uploaded to the AWG. This can be very usefull to verify, that
        the upload worked as expected.

        :param wavename: Identifier of the
         uploaded sequence block to query and plot.
        :type wavename: str
        """
        marker = self.instance.query_binary_values(
            'wlist:waveform:marker:data? "' + wavename + '"', datatype="B"
        )
        analog = self.instance.query_binary_values(
            'wlist:waveform:data? "' + wavename + '"'
        )
        markers = np.zeros((4, len(marker)))
        print(np.shape(markers), np.shape(analog))
        for i, mark in enumerate(marker):
            num = bin(mark)[2:]
            if not len(num) < 5:
                for j in range(1, 5):
                    try:
                        markers[-j, i] = int(num[-(j + 4)])
                    except Exception:
                        break

        plt.plot(np.asarray((analog)) * 0.5 + 4)
        plt.plot(markers[0, :] * 0.5 + 3)
        plt.plot(markers[1, :] * 0.5 + 2)
        plt.plot(markers[2, :] * 0.5 + 1)
        plt.plot(markers[3, :] * 0.5 + 0)
        plt.show()


class PStreamer(Synchroniser):
    def __init__(
        self, configuration: Dict[str, Any], channel_mapping: Dict[str, Any]
    ) -> None:
        super().__init__()
        self.channel_mapping = channel_mapping
        self._update_from_configuration(configuration)
        self.initial_configuration_dict = configuration
        if configuration["address"] == "None":
            self._find_pulse_streamers()

    def __repr__(self) -> str:
        return f"PStreamer(configuration: {self.initial_configuration_dict}, channel_mapping: {self.channel_mapping})"

    def __str__(self) -> str:
        return f"Synchronizer of type PStreamer(configuration: {self.initial_configuration_dict}, channel_mapping: {self.channel_mapping})"

    def _find_pulse_streamers(self) -> None:
        devices = findPulseStreamers()
        if devices:
            print("Detected PulseStreamer: ")
            print(devices)
            print("----------------------------------------------------\n")
            self.address = devices[0][0]
        else:
            print("No PulseStreamers found by autodetect.\n-------------------\n")
            logging.info("Pulse Streamer not found".ljust(
                65, ".") + "[failed]")

    def open(self) -> None:
        """
        Opens the connection with the given device of IP = ip_address.
        If an IP is not introduced -- search a device in the network.
        If an IP is introduced -- checks if correct and tries to connect.
        """
        # if no IP adress is provided, try to detect one:
        try:
            self.pulser = PulseStreamer(self.address)
            logging.info(
                f"Pulse Streamer connected at {self.address}".ljust(
                    65, ".") + "[done]"
            )
            print("Connected.\n-------------------------------------------\n")
        except AssertionError:
            logging.exception(
                f"No pulse streamer with the IP address {self.address}".ljust(
                    65, ".")
                + "[failed]"
            )

    def close(self) -> None:
        """
        There is no function for closing the connection of the device. We have
        tested that running thousands of connections does not slow down the
        execution, we assume we can call pass on the close function.
        """

    def stop(self) -> None:
        """
        Function that stofull_pulse_list the playing sequence and sets all
        the channels to a ZERO state (0V).
        """
        try:
            # define the final state of the Pulsestreamer
            _ = OutputState.ZERO()
            # force the final state.
            self.pulser.forceFinal()
            # print a text if the program has successfully ended
            if not self.pulser.isStreaming():
                print("Stop PulseStreamer: The sequence has been stoped.")
                logging.info(
                    "Pulse Streamer: stopped pulse sequence execution".ljust(
                        65, ".")
                    + "[done]"
                )
            else:
                logging.warning(
                    "Warning full_pulse_listtreamer.stop(): The sequence could\
                            not be stoped".ljust(
                        65, "."
                    )
                    + "[done]"
                )

        except AttributeError:
            logging.exception(
                "Pulse Streamer: error stopping pulse sequence".ljust(65, ".")
                + "[done]"
            )

    def writeDigSeq(self, channel_key: str) -> List[Tuple[int, int]]:
        """
        Parameters
        ----------
        channel_key : str
            channel_key of the pulse to be written (LASER, MW or READ)

        Recieves a dictionary of pulses and returns sequence for the
        PulseStreamer of the given channel: LASER, MW or READ.
        """
        self.channel_key = channel_key
        self.seq = []  # sequence of the channel
        pointer_i = 0  # pointer in time
        # Check if the asked channel_key exists in the file
        if self.channel_key not in list(self.pulse_list.keys()):
            logging.error("KeyError: No element named " +
                          str(self.channel_key) + ".")
            raise KeyError

        for i in range(len(self.pulse_list[self.channel_key])):
            # Start and length of the pulse turned into
            # float in case it has str format.
            start_pulse_i = (
                float(
                    self.pulse_list.get(self.channel_key)
                    .get("pulse" + str(i + 1))
                    .get("start")
                )
                * 1e3
            )
            len_pulse_i = (
                float(
                    self.pulse_list.get(self.channel_key)
                    .get("pulse" + str(i + 1))
                    .get("duration")
                )
                * 1e3
            )
            # Check if pulses are well defined
            if pointer_i > start_pulse_i:
                logging.error(
                    "Error: "
                    + self.channel_key
                    + " sequence definition makes no sense, pulses are overlaping!"
                )
                raise PulseSequenceError

            # Check for unsupported analog signals
            freq_pulse_i = (
                self.pulse_list.get(self.channel_key)
                .get("pulse" + str(i + 1))
                .get("frequency")
            )
            if freq_pulse_i != 0:
                logging.warning(
                    "Warning: Frequency different than 0. This programm does not support analog signals. Set frequency to 0."
                )
                raise PulseSequenceError

            ampl_pulse_i = (
                self.pulse_list.get(self.channel_key)
                .get("pulse" + str(i + 1))
                .get("amplitude")
            )
            if ampl_pulse_i != 1 or ampl_pulse_i is None:
                logging.warning(
                    "Warning: Amplitude of the pulse different than 1 (can only be 0 or 1). This programm does not support analog signals. Set amplitude to 1."
                )
                raise PulseSequenceError

            phase_pulse_i = (
                self.pulse_list.get(self.channel_key)
                .get("pulse" + str(i + 1))
                .get("phase")
            )
            if phase_pulse_i != 0:
                logging.warning(
                    "Warning: Phase of the pulse different than 0. This programm does not support analog signals. Set amplitude to 1."
                )
                raise PulseSequenceError

            # Check for non-multples of the sampling time.
            if (start_pulse_i - round(start_pulse_i) != 0) or (
                len_pulse_i - round(len_pulse_i) != 0
            ):
                logging.warning(
                    "Warning: Sampling unit is 1ns. Time values are being rounded."
                )
                # Round the values and turn into integers
                start_pulse_i = int(round(start_pulse_i))
                len_pulse_i = int(round(len_pulse_i))
                # Append a low and a high for each pulse: ___----
                self.seq.append((start_pulse_i - pointer_i, 0))
                self.seq.append((len_pulse_i, 1))
                # Update pointer
                pointer_i = start_pulse_i + len_pulse_i

            else:
                # Turn into integers
                start_pulse_i = int(start_pulse_i)
                len_pulse_i = int(len_pulse_i)
                # Append a low and a high for each pulse: ___----
                self.seq.append((start_pulse_i - pointer_i, 0))
                self.seq.append((len_pulse_i, 1))
                # Update pointer
                pointer_i = start_pulse_i + len_pulse_i

        # Check if the sequence is longer than the defined total time.
        if pointer_i > self.total_duration and self.total_duration_unparsed != "ignore":
            logging.error(
                f"Error: {self.channel_key} duration exceeds the defined total time."
            )
            raise PulseSequenceError
        # Add the final low to make the sequence last its length
        if self.total_duration_unparsed != "ignore":
            self.seq.append((self.total_duration - pointer_i, 0))
        return self.seq

    def plot_sequence(self) -> None:
        """
        From the given file plots the defined sequences
        """
        # check if the sequence has been loaded.
        if self.pulser.isStreaming() is True:
            self.sequence.plot()
        else:
            print(
                "Warning (plot_sequence()): No sequence is streaming in the PulseStreamer."
            )

    def load_sequence(self) -> None:
        """
        Calls the WriteDigSig() function and loads the corresponding sequences
        to the respective channels.
        """
        try:
            # Selected folder:
            self.yaml_file = set_up.get_seq_dir() / "sequence.yaml"
            with open(self.yaml_file, "r", encoding="utf-8") as file:
                full_pulse_list = yaml.load(file, Loader=yaml.FullLoader)
            sequence_order = full_pulse_list["sequencing_order"]
            sequencing_repeats = full_pulse_list["sequencing_repeats"]

            total_duration_unparsed = full_pulse_list["total_duration"]
            self.total_duration_unparsed = total_duration_unparsed
            if total_duration_unparsed == "ignore":
                self.total_duration = np.inf
            if total_duration_unparsed != "ignore":
                total_duration = float(
                    total_duration_unparsed) * 1e3  # convert to ns
                if total_duration - round(total_duration) != 0:
                    logging.warning(
                        "Warning: The total duration is not multiple of the\
                                sampling time and is being rounded!".ljust(
                            65, "."
                        )
                        + "[WARNING]"
                    )
                    self.total_duration = int(round(total_duration))
                else:
                    self.total_duration = int(total_duration)

            # Generate Sequence objects for all pulseseqeunce blocks.
            # These will be sequenced together later.
            sequences_to_write = {}
            for block in set(sequence_order):
                sequences_to_write[block] = Sequence()
                self.pulse_list = full_pulse_list[block]
                self.check_types(self.pulse_list)
                for channel in self.pulse_list:
                    sequences_to_write[block].setDigital(
                        self.channel_mapping[channel], self.writeDigSeq(
                            channel)
                    )
            self.sequence = Sequence()
            for block, repetitions in zip(sequence_order, sequencing_repeats):
                self.sequence += repetitions * sequences_to_write[block]

        except AttributeError:
            logging.exception("pulseseqeunce upload failed")

    def check_types(self, pulse_list) -> None:
        for channel in pulse_list:
            for pulse, pulse_params in pulse_list[channel].items():
                for par, par_value in pulse_params.items():
                    pulse_list[channel][pulse][par] = float(par_value)

    def run(self) -> None:
        """
        Function that triggers the device:
        send trigger + play sequence one time.
        For now pass, write it later.
        """
        try:
            # never runs the seq
            n_runs = 1

            # reset the device - all outputs 0V
            self.pulser.reset()
            self.pulser.constant(OutputState.ZERO())  # all outputs 0V
            final = OutputState.ZERO()

            # Start the sequence after the upload and disable
            # the retrigger-function
            start = TriggerStart.IMMEDIATE
            rearm = TriggerRearm.MANUAL
            self.pulser.setTrigger(start=start, rearm=rearm)

            # upload the sequence and arm the device
            self.pulser.stream(self.sequence, n_runs, final)
            while self.pulser.isStreaming():
                pass
            # check if the sequence has been started correctly.
            logging.info("Pulse Strearmer: sent run signal".ljust(
                65, ".") + "[done]")

        except AttributeError:
            logging.exception(
                "Pulse Strearmer: problem setting to run".ljust(
                    65, ".") + "[done]"
            )

    def trigger(self) -> None:
        """
        Function that sets the Pulser  to do one loop of the previously-
        defined sequence. It does not ask for a Trigger. It sets the final
        state to the ZERO state. Resets the channels before re-streaming.
        """
        self.pulser.rearm()
        self.pulser.startNow()
        logging.info(
            "Pulse Strearmer: Sent signal to play sequence".ljust(
                65, ".") + "[done]"
        )


class MockGenerator(Synchroniser):
    def __init__(self, configuration: Dict[str, Any], channel_mapping: Dict[str, Any]):
        self.channel_mapping = channel_mapping
        self.device_type: str = "MockGenerator"

        Synchroniser.__init__(self)
        self.initial_configuration_dict = configuration
        if configuration is not None:
            self._update_from_configuration(configuration)
        logging.info("MockSynchroniser instance created".ljust(
            65, ".") + "[done]")

    def __repr__(self) -> str:
        return f"MockGenerator(configuration: {self.initial_configuration_dict}, channel_mapping: {self.channel_mapping})"

    def __str__(self) -> str:
        return f"Synchronizer of type MockGenerator(configuration: {self.initial_configuration_dict}, channel_mapping: {self.channel_mapping})"

    def open(self) -> None:
        logging.info("Opened MockSynchroniser".ljust(65, ".") + "[done]")

    def load_sequence(self) -> None:
        try:
            self.yaml_file = set_up.get_seq_dir() / "sequence.yaml"
            with open(self.yaml_file, "r", encoding="utf-8") as file:
                full_pulse_list = yaml.load(file, Loader=yaml.FullLoader)
            total_duration = (
                float(full_pulse_list["total_duration"]) * 1e3
            )  # convert to ns
            _ = full_pulse_list["sequencing_order"]
            _ = full_pulse_list["sequencing_repeats"]
            if total_duration - round(total_duration) != 0:
                logging.warning(
                    "Warning: The total duration is not multiple of the sampling time and is being rounded!"
                )
                self.total_duration = int(round(total_duration))
            else:
                self.total_duration = int(total_duration)

            logging.info(
                "Loaded sequence for MockSynchroniser".ljust(
                    65, ".") + "[done]"
            )

        except AttributeError:
            logging.exception(
                "Caught attribute error when writing loading from yaml pulse sequence"
            )

    def run(self) -> None:
        logging.info("Sent run to MockSynchroniser".ljust(65, ".") + "[done]")

    def trigger(self) -> None:
        logging.info("Sent trigger from MockSynchroniser".ljust(
            65, ".") + "[done]")

    def stop(self) -> None:
        logging.info("Stopped MockSynchroniser".ljust(65, ".") + "[done]")

    def close(self) -> None:
        logging.info("Closed MockSynchroniser".ljust(65, ".") + "[done]")


class PulseBlaster(Synchroniser):
    """
    Synchroniser implementation for SpinCore PulseBlasterESR-PRO boards
    (e.g., PBESR-PRO-500-PCI, Firmware ID 17-16).

    Handles instruction quantization, Short-Pulse control bits (bits 21-23),
    and sequence programming via SpinAPI.
    """

    # Mapping from clock-cycle count (1..5) to SpinCore Short-Pulse flag bits (bits 23-21).
    # For standard instructions (>= 6 clock cycles), bits 23-21 must be set to spapi.ON (0xE00000).
    SHORT_PULSE_FLAGS: Dict[int, int] = {
        1: spapi.ONE_PERIOD,    # 0x200000 -> 1 clock period  (2 ns @ 500 MHz)
        2: spapi.TWO_PERIOD,    # 0x400000 -> 2 clock periods (4 ns @ 500 MHz)
        3: spapi.THREE_PERIOD,  # 0x600000 -> 3 clock periods (6 ns @ 500 MHz)
        4: spapi.FOUR_PERIOD,   # 0x800000 -> 4 clock periods (8 ns @ 500 MHz)
        5: spapi.FIVE_PERIOD,   # 0xA00000 -> 5 clock periods (10 ns @ 500 MHz)
    }

    def __init__(
        self, configuration: Dict[str, Any], channel_mapping: Dict[str, Any]
    ) -> None:
        """
        Configure the PB board core clock frequency, minimum instruction
        clock cycles, and PB channel connections.
        """
        if spapi is None:
            raise RuntimeError(
                "This class requires 'spinapi' by SpinCore to be installed and functional"
            )
        self.device_type: str = "PulseBlaster"
        self.samprate: float = 500.0  # Core clock in MHz (1 cycle = 2 ns)
        # PBESR-PRO-500 requires 6 clock cycles (12 ns) for standard instructions;
        # 1 to 5 cycles (2-10 ns) are handled via the Short-Pulse feature.
        self.pb_min_instr_clk_cycles: int = 6
        self.channel_mapping = channel_mapping

        Synchroniser.__init__(self)
        self.attribute_map["sampling_rate"] = self._set_sampling_rate_attribute
        self.attribute_map["min_instr_clk_cycles"] = self._set_min_instr_clk_cycles
        self.initial_configuration_dict = configuration
        if configuration is not None:
            self._update_from_configuration(configuration)

    def __repr__(self) -> str:
        return (
            f"PulseBlaster(configuration: {self.initial_configuration_dict}, "
            f"channel_mapping: {self.channel_mapping})"
        )

    def __str__(self) -> str:
        return (
            f"Synchronizer of type PulseBlaster(configuration: {self.initial_configuration_dict}, "
            f"channel_mapping: {self.channel_mapping})"
        )

    def open(self) -> None:
        """Initialize the PulseBlaster hardware and set its core clock."""
        self.configure_pb()

    def load_sequence(self) -> None:
        """Compile the YAML sequence into bitmasks/durations and upload to the board."""
        yaml_sequence_transpiler = PulseBlasterSequence(self.channel_mapping)
        yaml_sequence_transpiler.parse_pulse_sequence_file()
        channel_bit_mask, pulse_duration_list = yaml_sequence_transpiler.compile()
        self.program_pb(channel_bit_mask, pulse_duration_list)

    def close(self) -> None:
        """Release communication with the PulseBlaster board."""
        status = spapi.pb_close()
        self.error_catcher(status)

    def run(self) -> None:
        """Start execution of the programmed pulse sequence."""
        status = spapi.pb_start()
        self.error_catcher(status)
        print(colored("Started execution of Pulseblaster card pulse program!", "green"))

    def trigger(self) -> None:
        """Trigger execution of the programmed pulse sequence."""
        status = spapi.pb_start()
        self.error_catcher(status)
        print(colored("Started execution of Pulseblaster card pulse program!", "green"))

    def stop(self) -> None:
        """Stop execution of the pulse sequence and reset TTL outputs to LOW."""
        status = spapi.pb_stop()
        self.error_catcher(status)
        print(colored("Stopped execution of Pulseblaster card pulse program!", "green"))

    def error_catcher(self, status: int) -> None:
        """Check SpinAPI return codes (< 0 indicates an error) and exit on failure."""
        if status < 0:
            print("Error: ", spapi.pb_get_error())
            sys.exit()

    def configure_pb(self) -> None:
        """Initialize the PulseBlaster board and configure the core clock frequency."""
        spapi.pb_set_debug(0)
        status = spapi.pb_init()
        self.error_catcher(status)
        spapi.pb_core_clock(self.samprate)

    def _quantize_duration_and_flags(
        self, raw_bitmask: int, pulse_duration_us: float
    ) -> Tuple[int, float]:
        """
        Convert a requested pulse duration (in microseconds) to the nearest
        integer number of clock cycles (using round-to-even) and attach the
        required PulseBlaster control bits (bits 21-23).

        Parameters
        ----------
        raw_bitmask : int
            Output TTL channel bitmask (bits 0-20).
        pulse_duration_us : float
            Requested instruction duration in microseconds.

        Returns
        -------
        Tuple[int, float]
            (full_flag_word, hardware_duration_us) to pass to pb_inst_pbonly.
        """
        # Clock period in microseconds (e.g., 1 / 500 MHz = 0.002 us = 2 ns)
        clk_period_us = 1.0 / self.samprate
        min_instr_us = self.pb_min_instr_clk_cycles * clk_period_us

        # Quantize duration to nearest integer clock cycle (round-half-to-even)
        clk_cycles = max(1, round(pulse_duration_us * self.samprate))
        snapped_duration_us = clk_cycles * clk_period_us

        if not np.isclose(pulse_duration_us, snapped_duration_us, rtol=0, atol=1e-9):
            logging.warning(
                f"Pulse duration {pulse_duration_us} us is not an integer multiple of "
                f"{clk_period_us * 1e3:.1f} ns ({clk_cycles} cycles). "
                f"Rounded to {snapped_duration_us} us."
            )

        if clk_cycles < self.pb_min_instr_clk_cycles:
            # Short-Pulse mode (1..5 clock cycles):
            # Bits 23-21 encode the active pulse width in clock periods, while the
            # hardware instruction length is held at the minimum instruction duration.
            short_pulse_bits = self.SHORT_PULSE_FLAGS[clk_cycles]
            full_flags = raw_bitmask | short_pulse_bits
            hw_duration_us = min_instr_us
        else:
            # Normal mode (>= 6 clock cycles):
            # Bits 23-21 must be 111 (spapi.ON = 0xE00000) so outputs stay enabled
            # for the entire instruction duration.
            full_flags = raw_bitmask | spapi.ON
            hw_duration_us = snapped_duration_us

        return full_flags, hw_duration_us

    def program_pb(
        self, channel_bit_masks: List[int], pulse_duration_list: List[float]
    ) -> None:
        """
        Program the PulseBlaster instruction memory from compiled channel
        bitmasks and durations (in microseconds).
        """
        self.start_programming()

        min_instr_us = self.pb_min_instr_clk_cycles / self.samprate
        num_instructions = len(channel_bit_masks)
        start_instr_num = 0

        for i, (raw_bitmask, pulse_duration_us) in enumerate(
            zip(channel_bit_masks, pulse_duration_list)
        ):
            full_flags, hw_duration_us = self._quantize_duration_and_flags(
                raw_bitmask, pulse_duration_us
            )

            # Determine instruction opcode:
            # First and intermediate steps CONTINUE; final step BRANCHes back to start.
            if i == num_instructions - 1:
                opcode = spapi.Inst.BRANCH
                inst_data = start_instr_num
            else:
                opcode = spapi.Inst.CONTINUE
                inst_data = 0

            # SpinAPI expects duration in nanoseconds (hw_duration_us * spapi.us)
            status = spapi.pb_inst_pbonly(
                full_flags,
                opcode,
                inst_data,
                hw_duration_us * spapi.us,
            )
            self.error_catcher(status)

            if i == 0:
                start_instr_num = status

        # Append final STOP instruction (12 ns at 500 MHz)
        status = spapi.pb_inst_pbonly(
            0, spapi.Inst.STOP, 0, min_instr_us * spapi.us
        )
        self.error_catcher(status)

        self.stop_programming()
        print(colored("Pulse sequence is loaded to Pulseblaster card!", "green"))

    def start_programming(self) -> None:
        """Begin writing instructions to PulseBlaster pulse program memory."""
        status = spapi.pb_start_programming(spapi.PULSE_PROGRAM)
        self.error_catcher(status)

    def stop_programming(self) -> None:
        """Finish writing instructions to PulseBlaster pulse program memory."""
        status = spapi.pb_stop_programming()
        self.error_catcher(status)

    def _set_sampling_rate_attribute(self, samprate: float) -> None:
        self.samprate = float(samprate)

    def _set_min_instr_clk_cycles(self, clk_cycles: int) -> None:
        self.pb_min_instr_clk_cycles = int(clk_cycles)
